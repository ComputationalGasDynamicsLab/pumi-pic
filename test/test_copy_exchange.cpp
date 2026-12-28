/* CopyExchange against Mesh::reduceCommArray, for a field summed from the
 * elements this rank owns, as particles that stay in the core would sum it.
 * All values are whole numbers, so both must agree exactly. */
#include <fstream>
#include <Omega_h_for.hpp>
#include <Omega_h_file.hpp>
#include <Omega_h_array_ops.hpp>
#include <pumipic_mesh.hpp>
#include <pumipic_copy_exchange.hpp>

namespace o = Omega_h;

//Marks the vertices of the elements this rank owns
o::Read<o::I8> markCoreVertices(pumipic::Mesh& picparts) {
  const int rank = picparts.comm()->rank();
  const int nvpe = picparts.dim() + 1;
  const auto elem_verts = picparts.mesh()->ask_elem_verts();
  const auto elem_owners = picparts.entOwners(picparts.dim());
  o::Write<o::I8> marked(picparts.nents(0), 0);
  auto mark = OMEGA_H_LAMBDA(const o::LO elem) {
    if (elem_owners[elem] != rank) return;
    for (int i = 0; i < nvpe; ++i)
      Kokkos::atomic_store(&(marked[elem_verts[elem*nvpe + i]]), o::I8(1));
  };
  o::parallel_for(picparts.nelems(), mark, "mark");
  return marked;
}

//Adds a whole number per value from each owned element to its vertices
template <class T>
o::Write<T> depositFromCore(pumipic::Mesh& picparts, int nvals) {
  const int rank = picparts.comm()->rank();
  const int nvpe = picparts.dim() + 1;
  const auto elem_verts = picparts.mesh()->ask_elem_verts();
  const auto elem_owners = picparts.entOwners(picparts.dim());
  const auto gids = picparts.globalIds(picparts.dim());
  o::Write<T> values(picparts.nents(0)*nvals, 0);
  auto deposit = OMEGA_H_LAMBDA(const o::LO elem) {
    if (elem_owners[elem] != rank) return;
    for (int i = 0; i < nvpe; ++i)
      for (int j = 0; j < nvals; ++j)
        Kokkos::atomic_add(&(values[elem_verts[elem*nvpe + i]*nvals + j]),
                           T(1 + (gids[elem] + i + 7*j) % 101));
  };
  o::parallel_for(picparts.nelems(), deposit, "deposit");
  return values;
}

//Counts the entries that differ from expected where the vertex is owned or
//marked, and from untouched at the other copies
template <class T>
o::LO countWrong(pumipic::Mesh& picparts, o::Read<o::I8> marked, int nvals,
                 o::Write<T> values, o::Write<T> expected,
                 o::Write<T> untouched) {
  const int rank = picparts.comm()->rank();
  const auto owners = picparts.entOwners(0);
  o::Write<o::LO> wrong(values.size(), 0);
  auto compare = OMEGA_H_LAMBDA(const o::LO i) {
    const o::LO vtx = i / nvals;
    const bool exchanged = owners[vtx] == rank || marked[vtx];
    wrong[i] = values[i] != (exchanged ? expected[i] : untouched[i]);
  };
  o::parallel_for(values.size(), compare, "compare");
  return o::get_sum(o::LOs(wrong));
}

template <class T>
o::Write<T> numbered(o::LO size, int rank) {
  o::Write<T> values(size);
  auto set = OMEGA_H_LAMBDA(const o::LO i) {values[i] = T(1 + i + 1000003*rank);};
  o::parallel_for(size, set, "numbered");
  return values;
}

template <class T>
int check(pumipic::Mesh& picparts, const pumipic::CopyExchange& exchange,
          o::Read<o::I8> marked, int nvals, const char* type) {
  const int rank = picparts.comm()->rank();
  int failures = 0;
  auto report = [&](const char* name, o::LO wrong) {
    if (wrong == 0) return;
    printf("[FAILED] rank %d: %s, %s, %d values per vertex: %d wrong\n", rank,
           name, type, nvals, wrong);
    ++failures;
  };
  //two rounds: the second uses the buffers of the first
  for (int round = 0; round < 2; ++round) {
    auto expected = depositFromCore<T>(picparts, nvals);
    auto values = o::deep_copy(o::Read<T>(expected));
    auto before = o::deep_copy(o::Read<T>(expected));
    picparts.reduceCommArray(0, pumipic::Mesh::SUM_OP, expected);
    exchange.sumToOwners(values);
    exchange.copyFromOwners(values);
    report("sum", countWrong<T>(picparts, marked, nvals, values, expected, before));

    auto owner_values = numbered<T>(picparts.nents(0)*nvals, rank);
    auto copied = o::deep_copy(o::Read<T>(owner_values));
    before = o::deep_copy(o::Read<T>(owner_values));
    picparts.reduceCommArray(0, pumipic::Mesh::BCAST_OP, owner_values);
    exchange.copyFromOwners(copied);
    report("copy", countWrong<T>(picparts, marked, nvals, copied, owner_values,
                                 before));
  }
  return failures;
}

int main(int argc, char** argv) {
  pumipic::Library pic_lib(&argc, &argv);
  o::Library& lib = pic_lib.omega_h_lib();
  const int rank = lib.world()->rank();
  if (argc != 4) {
    if (!rank)
      fprintf(stderr, "Usage: %s <mesh> <partition filename> <buffer layers>\n",
              argv[0]);
    return EXIT_FAILURE;
  }
  o::Mesh mesh = o::read_mesh_file(argv[1], lib.self());
  o::HostWrite<o::LO> host_owners(mesh.nelems());
  std::ifstream in_str(argv[2]);
  for (o::LO i = 0; i < mesh.nelems(); ++i) {
    if (!(in_str >> host_owners[i])) {
      fprintf(stderr, "[FAILED] cannot read the partition %s\n", argv[2]);
      return EXIT_FAILURE;
    }
  }
  pumipic::Mesh picparts(mesh, o::LOs(host_owners.write()), atoi(argv[3]), 0);

  int failures = 0;
  const auto marked = markCoreVertices(picparts);
  const pumipic::CopyExchange exchange(picparts, 0, marked);
  failures += check<o::LO>(picparts, exchange, marked, 1, "LO");
  failures += check<o::Real>(picparts, exchange, marked, 1, "Real");
  failures += check<o::Real>(picparts, exchange, marked, 3, "Real");

  //every copy marked: the same as reduceCommArray at every vertex
  const o::Read<o::I8> all(picparts.nents(0), 1);
  const pumipic::CopyExchange exchange_all(picparts, 0, all);
  failures += check<o::Real>(picparts, exchange_all, all, 3, "Real, all copies");
  //no copy marked: nothing is exchanged and nothing changes
  const o::Read<o::I8> none(picparts.nents(0), 0);
  const pumipic::CopyExchange exchange_none(picparts, 0, none);
  auto values = numbered<o::Real>(picparts.nents(0), rank);
  const auto before = o::deep_copy(o::Reals(values));
  exchange_none.sumToOwners(values);
  exchange_none.copyFromOwners(values);
  if (!(o::Reals(values) == o::Reals(before)) || exchange_none.nCopies() != 0) {
    printf("[FAILED] rank %d: no copy marked, but values changed\n", rank);
    ++failures;
  }

  printf("rank %d: %d vertices, %d copies, %d of them exchanged\n", rank,
         picparts.nents(0), exchange_all.nCopies(), exchange.nCopies());
  int sums[2] = {failures, exchange.nCopies()};
  MPI_Allreduce(MPI_IN_PLACE, sums, 2, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
  if (sums[1] == 0) {
    if (!rank) printf("[FAILED] the partition shares no vertex\n");
    ++sums[0];
  }
  if (!rank && sums[0] == 0) printf("All tests passed\n");
  return sums[0] != 0;
}
