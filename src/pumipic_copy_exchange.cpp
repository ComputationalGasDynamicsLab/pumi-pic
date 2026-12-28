#include "pumipic_copy_exchange.hpp"
#include "pumipic_mesh.hpp"
#include <Omega_h_for.hpp>
#include <stdexcept>
#include <string>

using Omega_h::MpiTraits;

namespace pumipic {
  CopyExchange::CopyExchange(Mesh& mesh, int dim,
                             Omega_h::Read<Omega_h::I8> marked) :
    comm(mesh.comm()), nents(mesh.nents(dim)),
    buffers(std::make_shared<Buffers>()) {
    if (marked.size() != nents)
      throw std::invalid_argument("CopyExchange: one mark per entity is needed");
    const int rank = comm->rank();
    const int comm_size = comm->size();
    MPI_Comm mpi_comm = comm->get_impl();
    Omega_h::HostRead<Omega_h::I8> marked_host(marked);
    Omega_h::HostRead<Omega_h::LO> owners(mesh.entOwners(dim));
    Omega_h::HostRead<Omega_h::LO> rank_lids(mesh.rankLocalIndex(dim));

    //Marked copies in the order of their owners
    std::vector<int> num_copies(comm_size, 0), num_owned(comm_size, 0);
    Omega_h::LO num_core = 0;
    for (Omega_h::LO i = 0; i < nents; ++i) {
      if (owners[i] == rank)
        ++num_core;
      else if (marked_host[i])
        ++num_copies[owners[i]];
    }
    MPI_Alltoall(num_copies.data(), 1, MPI_INT, num_owned.data(), 1, MPI_INT,
                 mpi_comm);
    auto setRanks = [&](const std::vector<int>& counts, EntityList& list) {
      list.offsets.assign(1, 0);
      for (int i = 0; i < comm_size; ++i) {
        if (counts[i] == 0) continue;
        list.ranks.push_back(i);
        list.offsets.push_back(list.offsets.back() + counts[i]);
      }
    };
    setRanks(num_copies, copies);
    setRanks(num_owned, owned);

    std::vector<Omega_h::LO> next(comm_size, 0);
    for (std::size_t i = 0; i < copies.ranks.size(); ++i)
      next[copies.ranks[i]] = copies.offsets[i];
    Omega_h::HostWrite<Omega_h::LO> copy_ents(copies.offsets.back());
    //The owner knows an entity by its index in the core of the owner
    std::vector<Omega_h::LO> copy_lids(copies.offsets.back());
    std::vector<Omega_h::LO> lid_to_ent(num_core, -1);
    for (Omega_h::LO i = 0; i < nents; ++i) {
      if (owners[i] == rank) {
        lid_to_ent.at(rank_lids[i]) = i;
      } else if (marked_host[i]) {
        const Omega_h::LO index = next[owners[i]]++;
        copy_ents[index] = i;
        copy_lids[index] = rank_lids[i];
      }
    }

    //Tell each owner which of its entities are marked
    Omega_h::HostWrite<Omega_h::LO> owned_ents(owned.offsets.back());
    std::vector<MPI_Request> requests;
    requests.reserve(owned.ranks.size() + copies.ranks.size());
    for (std::size_t i = 0; i < owned.ranks.size(); ++i)
      MPI_Irecv(owned_ents.data() + owned.offsets[i],
                owned.offsets[i+1] - owned.offsets[i], MPI_INT, owned.ranks[i],
                0, mpi_comm, &requests.emplace_back());
    for (std::size_t i = 0; i < copies.ranks.size(); ++i)
      MPI_Isend(copy_lids.data() + copies.offsets[i],
                copies.offsets[i+1] - copies.offsets[i], MPI_INT,
                copies.ranks[i], 0, mpi_comm, &requests.emplace_back());
    MPI_Waitall(requests.size(), requests.data(), MPI_STATUSES_IGNORE);
    for (Omega_h::LO i = 0; i < owned_ents.size(); ++i)
      owned_ents[i] = lid_to_ent.at(owned_ents[i]);

    copies.ents = Omega_h::LOs(copy_ents.write());
    owned.ents = Omega_h::LOs(owned_ents.write());
  }

  template <class T>
  int CopyExchange::valuesPerEntity(Omega_h::Write<T> values) const {
    if (nents == 0 || values.size() % nents != 0)
      throw std::invalid_argument("CopyExchange: the array does not have the "
                                  "same number of values for each entity");
    return values.size() / nents;
  }

  //Packs the values of the entities in the order of the list
  template <class T>
  static void packValues(Omega_h::LOs ents, int nvals, Omega_h::Write<T> values,
                         Kokkos::View<T*, Kokkos::MemoryUnmanaged> packed) {
    auto pack = OMEGA_H_LAMBDA(const Omega_h::LO i) {
      for (int j = 0; j < nvals; ++j)
        packed(i*nvals + j) = values[ents[i]*nvals + j];
    };
    Omega_h::parallel_for(ents.size(), pack, "packCopyExchange");
  }

  //Adds received values to the entities start to end of the list. An entity
  //appears once among those of one rank, so no atomic operation is needed
  template <class T>
  static void addValues(Omega_h::LOs ents, Omega_h::LO start, Omega_h::LO end,
                        int nvals, Omega_h::Write<T> values,
                        Kokkos::View<const T*, Kokkos::MemoryUnmanaged> received) {
    auto add = OMEGA_H_LAMBDA(const Omega_h::LO i) {
      for (int j = 0; j < nvals; ++j)
        values[ents[start + i]*nvals + j] += received((start + i)*nvals + j);
    };
    Omega_h::parallel_for(end - start, add, "addCopyExchange");
  }

  template <class T>
  static void setValues(Omega_h::LOs ents, int nvals, Omega_h::Write<T> values,
                        Kokkos::View<const T*, Kokkos::MemoryUnmanaged> received) {
    auto set = OMEGA_H_LAMBDA(const Omega_h::LO i) {
      for (int j = 0; j < nvals; ++j)
        values[ents[i]*nvals + j] = received(i*nvals + j);
    };
    Omega_h::parallel_for(ents.size(), set, "setCopyExchange");
  }

  template <class T>
  Kokkos::View<const T*, Kokkos::MemoryUnmanaged>
  CopyExchange::exchange(const EntityList& send, const EntityList& recv,
                         int nvals, Omega_h::Write<T> values) const {
    const std::size_t num_send = std::size_t(send.ents.size()) * nvals;
    const std::size_t num_recv = std::size_t(recv.ents.size()) * nvals;
    Buffers& b = *buffers;
    auto grow = [](Buffer& buffer, Buffer::HostMirror& host, std::size_t size,
                   const std::string& name) {
      if (buffer.extent(0) >= size) return;
      buffer = Buffer(Kokkos::view_alloc(Kokkos::WithoutInitializing, name),
                      size);
      host = Kokkos::create_mirror_view(buffer);
    };
    grow(b.send, b.send_host, num_send*sizeof(T), "copy_exchange_send");
    grow(b.recv, b.recv_host, num_recv*sizeof(T), "copy_exchange_recv");

    MPI_Comm mpi_comm = comm->get_impl();
    std::vector<MPI_Request> requests;
    requests.reserve(send.ranks.size() + recv.ranks.size());
    T* recv_data = reinterpret_cast<T*>(b.recv_host.data());
    for (std::size_t i = 0; i < recv.ranks.size(); ++i)
      MPI_Irecv(recv_data + std::size_t(recv.offsets[i])*nvals,
                (recv.offsets[i+1] - recv.offsets[i])*nvals,
                MpiTraits<T>::datatype(), recv.ranks[i], 0, mpi_comm,
                &requests.emplace_back());
    if (num_send > 0) {
      packValues<T>(send.ents, nvals, values,
                    Kokkos::View<T*, Kokkos::MemoryUnmanaged>(
                        reinterpret_cast<T*>(b.send.data()), num_send));
      const auto used = std::make_pair(std::size_t(0), num_send*sizeof(T));
      Kokkos::deep_copy(Kokkos::subview(b.send_host, used),
                        Kokkos::subview(b.send, used));
    }
    const T* send_data = reinterpret_cast<const T*>(b.send_host.data());
    for (std::size_t i = 0; i < send.ranks.size(); ++i)
      MPI_Isend(send_data + std::size_t(send.offsets[i])*nvals,
                (send.offsets[i+1] - send.offsets[i])*nvals,
                MpiTraits<T>::datatype(), send.ranks[i], 0, mpi_comm,
                &requests.emplace_back());
    MPI_Waitall(requests.size(), requests.data(), MPI_STATUSES_IGNORE);
    if (num_recv > 0) {
      const auto used = std::make_pair(std::size_t(0), num_recv*sizeof(T));
      Kokkos::deep_copy(Kokkos::subview(b.recv, used),
                        Kokkos::subview(b.recv_host, used));
    }
    return Kokkos::View<const T*, Kokkos::MemoryUnmanaged>(
        reinterpret_cast<const T*>(b.recv.data()), num_recv);
  }

  template <class T>
  void CopyExchange::sumToOwners(Omega_h::Write<T> values) const {
    const int nvals = valuesPerEntity(values);
    const auto received = exchange<T>(copies, owned, nvals, values);
    for (std::size_t i = 0; i < owned.ranks.size(); ++i)
      addValues<T>(owned.ents, owned.offsets[i], owned.offsets[i+1], nvals,
                   values, received);
  }

  template <class T>
  void CopyExchange::copyFromOwners(Omega_h::Write<T> values) const {
    const int nvals = valuesPerEntity(values);
    const auto received = exchange<T>(owned, copies, nvals, values);
    setValues<T>(copies.ents, nvals, values, received);
  }

#define INST(T)                                                         \
  template void CopyExchange::sumToOwners(Omega_h::Write<T>) const;     \
  template void CopyExchange::copyFromOwners(Omega_h::Write<T>) const;

  INST(Omega_h::LO)
  INST(Omega_h::Real)
#undef INST
}
