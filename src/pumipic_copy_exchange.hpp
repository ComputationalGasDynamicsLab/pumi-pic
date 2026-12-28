#pragma once
#include <memory>
#include <vector>
#include <Omega_h_array.hpp>
#include <Omega_h_comm.hpp>
#include <Kokkos_Core.hpp>

namespace pumipic {
  class Mesh;

  /*! \brief CopyExchange exchanges the values of chosen copied entities
      between the picparts and the ranks that own the entities
      \details An entity of a picpart is a copy when another rank owns it.
               Mesh::reduceCommArray exchanges every copy. CopyExchange
               exchanges only the marked ones, so its messages are small when
               few copies carry a value: a field summed from the particles of
               the core elements needs only the entities on the core boundary.
               The lists of entities are built once, by the constructor. Each
               exchange packs the values of all neighbors in one kernel, and
               makes one copy to the host, one message per neighbor and one
               copy to the device. The buffers are kept between calls.
               Copies of the object share its buffers.
               As with reduceCommArray, the messages have tag 0 on the
               communicator of the picparts, and every call ends with all of
               its messages complete: no other message with this tag may be
               pending on that communicator when a call starts.
   */
  class CopyExchange {
  public:
    CopyExchange() = default;

    /*! \brief Builds the lists of entities to exchange
        \details Collective over the communicator of the picparts.
        \param mesh The picparts.
        \param dim The dimension of the entities.
        \param marked One value per entity of the picpart, nonzero for the
               copies to exchange. The value of an owned entity is not used.
     */
    CopyExchange(Mesh& mesh, int dim, Omega_h::Read<Omega_h::I8> marked);

    /*! \brief Adds the value of each marked copy to the value of its owner
        \details The copies keep their values. The contributions are added in
                 the order of the ranks, so the sum is the same in every call.
                 Collective over the communicator of the picparts.
        \param values The same number of values for each entity.
     */
    template <class T>
    void sumToOwners(Omega_h::Write<T> values) const;

    /*! \brief Sets each marked copy to the value of its owner
        \details The other copies keep their values. Collective over the
                 communicator of the picparts.
        \param values The same number of values for each entity.
     */
    template <class T>
    void copyFromOwners(Omega_h::Write<T> values) const;

    /*! \brief Returns the number of marked copies of this picpart */
    Omega_h::LO nCopies() const {return copies.ents.size();}

  private:
    //Entities to exchange, ordered by the rank they are exchanged with
    struct EntityList {
      Omega_h::LOs ents;
      std::vector<int> ranks;
      //offsets[i] to offsets[i+1] are the entities exchanged with ranks[i]
      std::vector<Omega_h::LO> offsets;
    };
    typedef Kokkos::View<char*> Buffer;
    struct Buffers {
      Buffer send, recv;
      Buffer::HostMirror send_host, recv_host;
    };

    template <class T>
    Kokkos::View<const T*, Kokkos::MemoryUnmanaged>
    exchange(const EntityList& send, const EntityList& recv, int nvals,
             Omega_h::Write<T> values) const;
    template <class T>
    int valuesPerEntity(Omega_h::Write<T> values) const;

    Omega_h::CommPtr comm;
    Omega_h::LO nents = 0;
    //The marked copies of this picpart, by owner
    EntityList copies;
    //The owned entities that other picparts marked, by picpart
    EntityList owned;
    std::shared_ptr<Buffers> buffers;
  };
}
