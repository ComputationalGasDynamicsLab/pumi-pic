#include <particle_structs.hpp>
#include "read_particles.hpp"

#ifdef PP_ENABLE_CAB
// a particle structure without members compiles too (never called)
template void ps::DPS<ps::MemberTypes<>, MemSpace>::migrate(
    kkLidView, kkLidView, ps::Distributor<MemSpace>, kkLidView, ps::MemberTypeViews);
#endif

int migrateSendRight(const char* name, PS* structure) {
  printf("migrateSendRight %s, rank %d\n", name, comm_rank);
  int fails = 0;
  kkLidView failures("fails", 1);

  kkLidView new_element("new_element", structure->capacity());
  kkLidView new_process("new_process", structure->capacity());

  int num_ptcls = structure->nPtcls();
  //Send even particles one process to the right
  auto pids = structure->get<0>();
  auto rnks = structure->get<3>();
  int local_rank = comm_rank;
  int local_csize = comm_size;
  int num_elems = structure->nElems();
  auto sendRight = PS_LAMBDA(const lid_t& e, const lid_t& p, const lid_t& mask) {
    if (mask) {
      new_element(p) = e;
      if (e == num_elems - 1)
        new_process(p) = (local_rank + 1) % local_csize;
      else
        new_process(p) = local_rank;
      rnks(p) = local_rank;
    }
    else {
      new_element(p) = e;
      new_process(p) = local_rank;
    }
  };
  ps::parallel_for(structure, sendRight, "sendRight");
  structure->migrate(new_element, new_process);

  pids = structure->get<0>();
  rnks = structure->get<3>();
  auto checkPostMigrate = PS_LAMBDA(const lid_t& e, const lid_t& p, const lid_t& mask) {
    if (mask) {
      const int pid = pids(p);
      const int rank = rnks(p);
      if (e == num_elems - 1 && rank == local_rank) {
        printf("[ERROR] Failed to send particle %d on rank %d\n",
               pid, local_rank);
        failures(0) = 1;
      }
      if (e != num_elems - 1 && rank != local_rank) {
        printf("[ERROR] Incorrectly received particle %d from rank %d to rank %d in element %d\n", pid, rank, local_rank, e);
        failures(0) = 1;
      }
    }
  };
  if (comm_size > 1)
    ps::parallel_for(structure, checkPostMigrate, "checkPostMigrate");
  fails += ps::getLastValue(failures);

  printf("migrateSendRight (Reverse) %s, rank %d\n", name, comm_rank);

  //Make a distributor
  int neighbors[3];
  neighbors[0] = comm_rank;
  neighbors[1] = (comm_rank - 1 + comm_size) % comm_size;
  neighbors[2] = (comm_rank + 1) % comm_size;
  ps::Distributor<typename PS::memory_space> dist(Kokkos::min(comm_size, 3), neighbors);

  new_element = kkLidView("new_element", structure->capacity());
  new_process = kkLidView("new_process", structure->capacity());
  auto sendBack = PS_LAMBDA(const lid_t& e, const lid_t& p, const lid_t& mask) {
    if (mask) {
      new_element(p) = e;
      new_process(p) = rnks(p);
    }
  };
  ps::parallel_for(structure, sendBack, "sendBack");
  structure->migrate(new_element, new_process, dist);

  failures = kkLidView("fails", 1);
  pids = structure->get<0>();
  rnks = structure->get<3>();
  auto checkPostBackMigrate = PS_LAMBDA(const lid_t& e, const lid_t& p, const lid_t& mask) {
    if (mask) {
      if (rnks(p) != local_rank) {
        printf("[ERROR] Test %s: Particle %d from rank %d was not sent back on rank %d\n",
               name, pids(p), rnks(p), local_rank);
        failures(0) = 1;
      }
    }
  };
  ps::parallel_for(structure, checkPostBackMigrate, "checkPostBackMigrate");

  fails += ps::getLastValue(failures);
  if (num_ptcls != structure->nPtcls()) {
    printf("[ERROR] Test %s: Structure does not have all of the particles it started with on rank %d\n", name, comm_rank);
    ++fails;
  }
  return fails;
}

int migrateSendToOne(const char* name, PS* structure) {
  printf("migrateSendToOne %s, rank %d\n", name, comm_rank);
  int fails = 0;
  kkLidView failures("fails", 1);

  int np = structure->nPtcls();
  kkLidView new_element("new_element", structure->capacity());
  kkLidView new_process("new_process", structure->capacity());

  auto int_slice = structure->get<0>();
  auto double_slice = structure->get<1>();
  kkLidView ptcls_set("ptcls_set", 1);
  auto comm_rank_local = comm_rank;
  auto setValues = PS_LAMBDA(const lid_t& elem_id, const lid_t& ptcl_id, const lid_t& mask) {
    int_slice(ptcl_id) = comm_rank_local;
    double_slice(ptcl_id,0) = comm_rank_local * 5;
    if (Kokkos::atomic_fetch_add(&ptcls_set(0), mask) < np*5/100)
      new_process[ptcl_id] = 0;
    else
      new_process[ptcl_id] = comm_rank_local;
    new_element[ptcl_id] = elem_id;
  };
  ps::parallel_for(structure, setValues, "setValues");
  structure->migrate(new_element, new_process);

  int np_send;
  if (comm_rank == 0)
    np_send = np;
  else
    np_send = np*5/100;
  int expected_np_0 = 0;
  MPI_Reduce(&np_send, &expected_np_0, 1, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);

  int nPtcls = structure->nPtcls();
  if (comm_rank == 0 && nPtcls != expected_np_0) {
    fprintf(stderr, "[ERROR] %s Rank 0 has incorrect number of particles (%d != %d)\n",
            name, nPtcls, expected_np_0);
    fails++;
  }
  else if (comm_rank != 0 && nPtcls != Kokkos::ceil(np*95.0/100)) {
    fprintf(stderr, "[ERROR] %s Rank %d has incorrect number of particles (%d != %d)\n",
            name, comm_rank, nPtcls, np*95/100);
    fails++;
  }

  int_slice = structure->get<0>();
  double_slice = structure->get<1>();
  auto checkValues = PS_LAMBDA(const lid_t& elm_id, const lid_t& ptcl_id, const lid_t& mask) {
    if (mask) {
      int rank = int_slice(ptcl_id);
      double val = double_slice(ptcl_id, 0);
      if (Kokkos::fabs(rank*5 - val) > .0005) {
        printf("[ERROR] %d Value fails on ptcl %d (%d %.2f) on %s", comm_rank_local, ptcl_id, rank*5, val, name);
        failures(0) = 1;
      }
    }
  };
  ps::parallel_for(structure, checkValues, "checkValues");
  fails += particle_structs::getLastValue(failures);
  return fails;
}


int migrateToEmptyAndRefill(const char* name, PS* structure) {
  printf("migrateToEmptyAndRefill %s, rank %d\n", name, comm_rank);

  int fails = 0;
  kkLidView failures("fails", 1);

  int originalPtcls = structure->nPtcls();

  kkLidView new_element("new_element", structure->capacity());
  kkLidView new_process("new_process", structure->capacity());

  int local_rank = comm_rank;
  int local_csize = comm_size;
  auto rnks = structure->get<3>();
  auto elem = structure->get<2>();
  int num_elems = structure->nElems();

  auto sendToOdd = PS_LAMBDA(const lid_t& e, const lid_t& p, const lid_t& mask) {
    rnks(p) = local_rank;
    elem(p) = e;
    if (mask) {
      if (local_rank % 2 == 0) {
        new_process(p) = (local_rank + 1) % local_csize;
        new_element(p) = num_elems - 1;
      }
      else {
        new_process(p) = local_rank;
        new_element(p) = e;
      }
    }
    else {
      new_element(p) = e;
      new_process(p) = local_rank;
    }
  };
  ps::parallel_for(structure, sendToOdd, "sendToOdd");
  structure->migrate(new_element, new_process);

  if (comm_rank % 2 == 0 && (comm_rank != 0 || comm_size % 2 == 0)) {
    if (structure->nPtcls() != 0) {
      ++fails;
      fprintf(stderr, "[ERROR] Particles remain on rank %d\n", comm_rank);
    }
    auto checkPtcls = PS_LAMBDA(const lid_t& e, const lid_t& p, const lid_t& mask) {
      if (mask) {
        failures(0) = 1;
        printf("[ERROR] Particle %d remains on rank %d\n", p, local_rank);
      }
    };
    ps::parallel_for(structure, checkPtcls, "checkPtcls");
  }
  else {
    if (structure->nPtcls() < originalPtcls) {
      ++fails;
      fprintf(stderr, "[ERROR] No particles on rank %d\n", comm_rank);
    }
    const int prev_rank = ((comm_rank - 1) + comm_size) % comm_size;
    auto new_rnks = structure->get<3>();
    auto checkPtcls = PS_LAMBDA(const lid_t& e, const lid_t& p, const lid_t& mask) {
      if (mask) {
        if (new_rnks(p) != local_rank && new_rnks(p) !=  prev_rank) {
          failures(0) = 1;
          printf("[ERROR] Particle %d is not from ranks %d or %d\n", p, local_rank, prev_rank);
        }
      }
    };
    ps::parallel_for(structure, checkPtcls, "checkPtcls");
  }

  //Send Particles back to original process
  rnks = structure->get<3>();
  new_element = kkLidView("new_element", structure->capacity());
  new_process = kkLidView("new_process", structure->capacity());
  auto sendToOrig = PS_LAMBDA(const lid_t& e, const lid_t& p, const lid_t& mask) {
    new_element(p) = e;
    if (mask) {
      new_process(p) = rnks(p);
    }
    else {
      new_process(p) = local_rank;
    }
  };
  ps::parallel_for(structure, sendToOrig, "sendToOrig");
  structure->migrate(new_element, new_process);

  if (structure->nPtcls() != originalPtcls) {
    ++fails;
    fprintf(stderr, "[ERROR] Number of particles does not match original on "
            "rank %d [%d != %d]\n", comm_rank, structure->nPtcls(), originalPtcls);
  }

  auto elems = structure->get<2>();
  new_element = kkLidView("new_element", structure->capacity());
  auto resetElements = PS_LAMBDA(const lid_t& e, const lid_t& p, const lid_t& mask) {
    if (mask) {
      new_element(p) = elems(p);
    }
    else {
      new_element(p) = e;
    }
  };
  structure->rebuild(new_element);

  fails += pumipic::getLastValue(failures);
  return fails;
}

/* Every member of a particle follows from its id: the particles go to ranks and
   elements that depend on the id, some are removed, and new ones are added. After
   the migration each particle is on its rank, in its element, with all its members,
   and none is lost or present twice. */
int migrateAllMembers(const char* name, PS* structure) {
  printf("migrateAllMembers %s, rank %d\n", name, comm_rank);
  const int num_elems = structure->nElems();
  int max_elems = 0;
  MPI_Allreduce(&num_elems, &max_elems, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
  if (max_elems == 0) return 0;

  int fails = 0;
  const int local_rank = comm_rank, local_csize = comm_size;
  const lid_t cap = structure->capacity();
  const lid_t num_new = 3 * comm_rank + 1;
  // ids are unique over the ranks
  const int first_id = comm_rank * 10000000;
  auto ids = structure->get<0>();
  auto vecs = structure->get<1>();
  auto shorts = structure->get<2>();
  auto ints = structure->get<3>();
  kkLidView new_element("new_element", cap);
  kkLidView new_process("new_process", cap);
  Kokkos::View<double*, MemSpace::device_type> before("before", 3);
  auto setParticles = PS_LAMBDA(const lid_t& e, const lid_t& p, const lid_t& mask) {
    // the slots that hold no particle get a rank and an element too
    new_process(p) = (p / 3) % local_csize;
    new_element(p) = 0;
    if (!mask) return;
    const int id = first_id + p;
    ids(p) = id;
    for (int i = 0; i < 3; i++)
      vecs(p, i) = id * 0.5 + i;
    shorts(p) = id % 1000;
    ints(p) = id * 2 + 1;
    if (id % 7 == 0) {
      new_element(p) = -1;
      new_process(p) = local_rank;
      return;
    }
    new_element(p) = id % num_elems;
    new_process(p) = (id / 3) % local_csize;
    Kokkos::atomic_add(&before(0), 1.0);
    Kokkos::atomic_add(&before(1), double(id));
    Kokkos::atomic_add(&before(2), double(id % 9973) * (id % 9973));
  };
  ps::parallel_for(structure, setParticles, "setParticles");

  // new particles stay on this rank
  kkLidView new_particle_elements("new_particle_elements", num_new);
  auto new_particles = particle_structs::createMemberViews<Types>(num_new);
  auto new_ids = particle_structs::getMemberView<Types,0>(new_particles);
  auto new_vecs = particle_structs::getMemberView<Types,1>(new_particles);
  auto new_shorts = particle_structs::getMemberView<Types,2>(new_particles);
  auto new_ints = particle_structs::getMemberView<Types,3>(new_particles);
  Kokkos::parallel_for("setNewParticles", num_new, KOKKOS_LAMBDA(const int& k) {
    const int id = first_id + cap + k;
    new_ids(k) = id;
    for (int i = 0; i < 3; i++)
      new_vecs(k, i) = id * 0.5 + i;
    new_shorts(k) = id % 1000;
    new_ints(k) = id * 2 + 1;
    new_particle_elements(k) = id % num_elems;
    Kokkos::atomic_add(&before(0), 1.0);
    Kokkos::atomic_add(&before(1), double(id));
    Kokkos::atomic_add(&before(2), double(id % 9973) * (id % 9973));
  });
  ps::Distributor<typename PS::memory_space> dist;
  structure->migrate(new_element, new_process, dist, new_particle_elements, new_particles);
  ps::destroyViews<Types>(new_particles);

  ids = structure->get<0>();
  vecs = structure->get<1>();
  shorts = structure->get<2>();
  ints = structure->get<3>();
  kkLidView wrong("wrong", 1);
  Kokkos::View<double*, MemSpace::device_type> after("after", 3);
  // a new particle is known by its id: its slot number is not below the capacity
  kkLidView caps("caps", comm_size);
  auto caps_h = ps::deviceToHost(caps);
  MPI_Allgather(&cap, 1, MPI_INT, caps_h.data(), 1, MPI_INT, MPI_COMM_WORLD);
  Kokkos::deep_copy(caps, caps_h);
  auto checkParticles = PS_LAMBDA(const lid_t& e, const lid_t& p, const lid_t& mask) {
    if (!mask) return;
    const int id = ids(p);
    const int from = id / 10000000;
    const bool is_new = id - from * 10000000 >= caps(from);
    bool ok = from >= 0 && from < local_csize;
    ok = ok && local_rank == (is_new ? from : (id / 3) % local_csize);
    ok = ok && e == id % num_elems && shorts(p) == id % 1000 && ints(p) == id * 2 + 1;
    for (int i = 0; i < 3; i++)
      ok = ok && vecs(p, i) == id * 0.5 + i;
    if (!ok) Kokkos::atomic_inc(&wrong(0));
    Kokkos::atomic_add(&after(0), 1.0);
    Kokkos::atomic_add(&after(1), double(id));
    Kokkos::atomic_add(&after(2), double(id % 9973) * (id % 9973));
  };
  ps::parallel_for(structure, checkParticles, "checkParticles");

  const lid_t num_wrong = ps::getLastValue(wrong);
  if (num_wrong) {
    fprintf(stderr, "[ERROR] %s: %d particles on rank %d have a wrong rank, element or member\n",
            name, num_wrong, comm_rank);
    ++fails;
  }
  auto before_h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), before);
  auto after_h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), after);
  double sum_before[3], sum_after[3];
  MPI_Allreduce(before_h.data(), sum_before, 3, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  MPI_Allreduce(after_h.data(), sum_after, 3, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  for (int i = 0; i < 3; i++)
    if (sum_before[i] != sum_after[i]) {
      if (!comm_rank)
        fprintf(stderr, "[ERROR] %s: particles lost or present twice, sum %d is %.17g, not %.17g\n",
                name, i, sum_after[i], sum_before[i]);
      ++fails;
    }
  return fails;
}
