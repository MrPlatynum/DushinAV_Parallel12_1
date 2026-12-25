"""Декартова топология «тор», суммы по кольцам соседей и распределение данных по блокам (лекции 5 и 6)."""

import math
from pathlib import Path

import numpy as np
from mpi4py import MPI

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Невязка ниже уровня ошибок округления: дальше x не меняется, а p += r / (r, r) переполнится.
RR_FLOOR = np.finfo(np.float64).eps ** 2


def should_stop(rr, rr0, tol=0.0):
    return rr <= max(tol * tol, RR_FLOOR) * rr0


def auxiliary_arrays_determination(M, num):
    if M < 0 or num < 1:
        raise ValueError("нужно M >= 0 и num >= 1")
    ave, res = divmod(M, num)
    rcounts = np.empty(num, dtype=np.int32)
    displs = np.empty(num, dtype=np.int32)
    displs[0] = 0
    for k in range(num):
        rcounts[k] = ave + 1 if k < res else ave
        if k > 0:
            displs[k] = displs[k - 1] + rcounts[k - 1]
    return rcounts, displs


class CommTimer:
    def __init__(self):
        self.total = 0.0

    def __call__(self, operation, *args, **kwargs):
        t0 = MPI.Wtime()
        operation(*args, **kwargs)
        self.total += MPI.Wtime() - t0


class RingSum:
    """
    Сумма вкладов всех процессов одного кольца тора (строки или столбца) через Sendrecv_replace —
    замена Allreduce из лекции 6: за size - 1 шагов вклад каждого процесса обходит всё кольцо.
    С replace=False вместо Sendrecv_replace — Sendrecv сразу в следующую ячейку, без лишних копий.
    """

    def __init__(self, comm_cart, source, dest, position, size, timer, replace=True):
        self.comm = comm_cart
        self.source, self.dest = source, dest
        self.position, self.size = position, size
        self.timer = timer
        self.replace = replace
        self.slots = {}

    def __call__(self, local):
        buf = np.array(local, dtype=np.float64).reshape(-1)
        n = buf.size
        slots = self.slots.get(n)
        if slots is None:
            slots = self.slots[n] = np.empty((self.size, n))
        slots[self.position] = buf
        for k in range(1, self.size):
            slot = (self.position - k) % self.size
            if self.replace:
                self.timer(
                    self.comm.Sendrecv_replace,
                    [buf, n, MPI.DOUBLE],
                    dest=self.dest,
                    sendtag=0,
                    source=self.source,
                    recvtag=MPI.ANY_TAG,
                )
                slots[slot] = buf
            else:
                self.timer(
                    self.comm.Sendrecv,
                    [slots[(slot + 1) % self.size], n, MPI.DOUBLE],
                    dest=self.dest,
                    sendtag=0,
                    recvbuf=[slots[slot], n, MPI.DOUBLE],
                    source=self.source,
                    recvtag=MPI.ANY_TAG,
                )
        # Вклады складываются в порядке номеров, а не в порядке прихода: иначе у каждого процесса сумма
        # отличалась бы в последних битах, и процессы могли бы по-разному решить, пора ли остановиться.
        return slots.sum(axis=0)


class CollectiveSum:
    """То же, что RingSum, но одним Allreduce в коммуникаторе строки или столбца."""

    def __init__(self, comm, timer):
        self.comm = comm
        self.timer = timer

    def __call__(self, local):
        buf = np.array(local, dtype=np.float64).reshape(-1)
        out = np.empty_like(buf)
        self.timer(
            self.comm.Allreduce,
            [buf, buf.size, MPI.DOUBLE],
            [out, buf.size, MPI.DOUBLE],
            op=MPI.SUM,
        )
        return out


def grid_side(comm):
    numprocs = comm.Get_size()
    q = math.isqrt(numprocs)
    if q * q != numprocs:
        if comm.Get_rank() == 0:
            print(
                f"Error: number of processes must be a perfect square (1, 4, 9, 16, ...), got {numprocs}",
                flush=True,
            )
        raise SystemExit(1)
    return q


class Grid:
    """
    Декартова топология «тор» num_row x num_col. Все номера ниже — номера в comm (коммуникаторе топологии):
    процесс rank стоит в строке rank // num_col и столбце rank % num_col. comm_row объединяет процессы
    одной строки сетки, comm_col — одного столбца.
    """

    def __init__(self, comm, reorder=True):
        q = grid_side(comm)
        self.num_row = self.num_col = q
        self.comm = comm.Create_cart(dims=(q, q), periods=(True, True), reorder=reorder)
        self.rank = self.comm.Get_rank()
        self.row, self.col = self.comm.Get_coords(self.rank)
        # Стандарт MPI нумерует декартову сетку по строкам; на этом держатся Range_incl и проверки rank < q.
        assert (self.row, self.col) == divmod(self.rank, q)
        self.comm_row = self.comm.Sub([False, True])
        self.comm_col = self.comm.Sub([True, False])
        assert self.comm_row.Get_rank() == self.col
        assert self.comm_col.Get_rank() == self.row
        self.neighbour_up, self.neighbour_down = self.comm.Shift(direction=0, disp=1)
        self.neighbour_left, self.neighbour_right = self.comm.Shift(direction=1, disp=1)

    @property
    def in_first_row(self):
        return self.row == 0

    @property
    def in_first_col(self):
        return self.col == 0

    def free(self):
        self.comm_row.Free()
        self.comm_col.Free()
        self.comm.Free()


class Layout:
    """Размеры блоков: rcounts/displs есть только на процессе 0, M_part и N_part — на всех."""

    def __init__(self, grid, M, N):
        self.M, self.N = M, N
        if grid.rank == 0:
            self.rcounts_M, self.displs_M = auxiliary_arrays_determination(
                M, grid.num_row
            )
            self.rcounts_N, self.displs_N = auxiliary_arrays_determination(
                N, grid.num_col
            )
        else:
            self.rcounts_M = self.displs_M = self.rcounts_N = self.displs_N = None

        M_part = np.array(0, dtype=np.int32)
        N_part = np.array(0, dtype=np.int32)
        # N_part различается между столбцами сетки: раздаём его по первой строке и рассылаем вниз по столбцам.
        if grid.in_first_row:
            grid.comm_row.Scatter(
                [self.rcounts_N, 1, MPI.INT], [N_part, 1, MPI.INT], root=0
            )
        grid.comm_col.Bcast([N_part, 1, MPI.INT], root=0)
        if grid.in_first_col:
            grid.comm_col.Scatter(
                [self.rcounts_M, 1, MPI.INT], [M_part, 1, MPI.INT], root=0
            )
        grid.comm_row.Bcast([M_part, 1, MPI.INT], root=0)
        self.M_part, self.N_part = int(M_part), int(N_part)


def broadcast_sizes(comm, shape):
    sizes = np.zeros(2, dtype=np.int64)
    if comm.Get_rank() == 0:
        sizes[:] = shape
    comm.Bcast([sizes, MPI.INT64_T], root=0)
    return int(sizes[0]), int(sizes[1])


def scatter_matrix(grid, layout, A):
    """
    Раздаёт блоки матрицы A (нужна только на процессе 0) по процессам сетки, как в лекции 5:
    строка блоков с номером m уходит через временный коммуникатор из процесса 0 и процессов строки m.
    """
    comm, comm_row, q = grid.comm, grid.comm_row, grid.num_col
    A_part = np.empty((layout.M_part, layout.N_part), dtype=np.float64)
    recvbuf = [A_part, layout.M_part * layout.N_part, MPI.DOUBLE]
    group = comm.Get_group()

    if grid.rank == 0:
        rcounts_M, displs_M = layout.rcounts_M, layout.displs_M
        rcounts_N, displs_N = layout.rcounts_N, layout.displs_N
        for m in range(grid.num_row):
            rows = A[slice(displs_M[m], displs_M[m] + rcounts_M[m])]
            # Блоки строки m лежат в a_temp подряд, каждый — непрерывным куском, как нужно для Scatterv.
            a_temp = np.concatenate(
                [
                    rows[:, slice(displs_N[n], displs_N[n] + rcounts_N[n])].ravel()
                    for n in range(q)
                ]
            )
            if m == 0:
                comm_row.Scatterv(
                    [
                        a_temp,
                        rcounts_M[m] * rcounts_N,
                        rcounts_M[m] * displs_N,
                        MPI.DOUBLE,
                    ],
                    recvbuf,
                    root=0,
                )
                continue
            group_temp = group.Range_incl([(0, 0, 1), (m * q, (m + 1) * q - 1, 1)])
            comm_temp = comm.Create(group_temp)
            # Первый элемент — сообщение самому процессу 0: он в этой строке блоков ничего не хранит.
            rcounts_temp = np.hstack((np.zeros(1, dtype=np.int32), rcounts_N))
            displs_temp = np.hstack((np.zeros(1, dtype=np.int32), displs_N))
            comm_temp.Scatterv(
                [
                    a_temp,
                    rcounts_M[m] * rcounts_temp,
                    rcounts_M[m] * displs_temp,
                    MPI.DOUBLE,
                ],
                [np.empty(0, dtype=np.float64), 0, MPI.DOUBLE],
                root=0,
            )
            comm_temp.Free()
            group_temp.Free()
    else:
        if grid.in_first_row:
            comm_row.Scatterv(None, recvbuf, root=0)
        for m in range(1, grid.num_row):
            group_temp = group.Range_incl([(0, 0, 1), (m * q, (m + 1) * q - 1, 1)])
            # Create — коллективная операция на всём comm, поэтому её вызывают все процессы.
            comm_temp = comm.Create(group_temp)
            if m * q <= grid.rank < (m + 1) * q:
                comm_temp.Scatterv(None, recvbuf, root=0)
            if comm_temp != MPI.COMM_NULL:
                comm_temp.Free()
            group_temp.Free()
    group.Free()
    return A_part


def scatter_row_vector(grid, layout, v, bcast=True):
    part = np.empty(layout.N_part, dtype=np.float64)
    if grid.in_first_row:
        sendbuf = (
            [v, layout.rcounts_N, layout.displs_N, MPI.DOUBLE]
            if grid.rank == 0
            else None
        )
        grid.comm_row.Scatterv(sendbuf, [part, layout.N_part, MPI.DOUBLE], root=0)
    if bcast:
        grid.comm_col.Bcast([part, layout.N_part, MPI.DOUBLE], root=0)
    return part


def scatter_col_vector(grid, layout, v):
    """Вектор длины M: части только у процессов первого столбца сетки."""
    part = np.empty(layout.M_part, dtype=np.float64)
    if grid.in_first_col:
        sendbuf = (
            [v, layout.rcounts_M, layout.displs_M, MPI.DOUBLE]
            if grid.rank == 0
            else None
        )
        grid.comm_col.Scatterv(sendbuf, [part, layout.M_part, MPI.DOUBLE], root=0)
    return part


def gather_row_vector(grid, layout, part):
    v = np.empty(layout.N, dtype=np.float64) if grid.rank == 0 else None
    if grid.in_first_row:
        recvbuf = (
            [v, layout.rcounts_N, layout.displs_N, MPI.DOUBLE]
            if grid.rank == 0
            else None
        )
        grid.comm_row.Gatherv([part, layout.N_part, MPI.DOUBLE], recvbuf, root=0)
    return v


def gather_col_vector(grid, layout, part):
    v = np.empty(layout.M, dtype=np.float64) if grid.rank == 0 else None
    if grid.in_first_col:
        recvbuf = (
            [v, layout.rcounts_M, layout.displs_M, MPI.DOUBLE]
            if grid.rank == 0
            else None
        )
        grid.comm_col.Gatherv([part, layout.M_part, MPI.DOUBLE], recvbuf, root=0)
    return v


def resolve_path(filename):
    path = Path(filename)
    if path.is_absolute() or path.exists():
        return path
    return PROJECT_ROOT / path


def read_numbers(filename):
    text = resolve_path(filename).read_text(encoding="utf-8")
    return np.array(text.split(), dtype=np.float64)


def read_input(data_dir, vector_file, vector_axis):
    """A размера M x N и вектор из vector_file длины N (vector_axis=1) или M (vector_axis=0)."""
    data_dir = Path(data_dir)
    values = resolve_path(data_dir / "in.dat").read_text(encoding="utf-8").split()
    if len(values) < 2:
        raise ValueError("in.dat: ожидаются два числа N и M")
    N, M = int(values[0]), int(values[1])
    if N <= 0 or M <= 0:
        raise ValueError("in.dat: размеры матрицы должны быть положительными")
    A = read_numbers(data_dir / "AData.dat")
    if A.size != M * N:
        raise ValueError(
            f"AData.dat: прочитано {A.size} чисел, ожидалось M*N = {M * N}"
        )
    v = read_numbers(data_dir / vector_file)
    expected = (M, N)[vector_axis]
    if v.size != expected:
        name = "MN"[vector_axis]
        raise ValueError(
            f"{vector_file}: длина вектора {v.size}, ожидалось {name} = {expected}"
        )
    return A.reshape(M, N), v


def load_on_root(comm, data_dir, vector_file, vector_axis):
    A = v = None
    error = None
    if comm.Get_rank() == 0:
        try:
            A, v = read_input(data_dir, vector_file, vector_axis)
        except (OSError, ValueError) as exc:
            error = str(exc)
    # Без этой рассылки остальные процессы зависли бы в ожидании Bcast от упавшего процесса 0.
    error = comm.bcast(error, root=0)
    if error is not None:
        if comm.Get_rank() == 0:
            print(f"Input error: {error}", flush=True)
        raise SystemExit(1)
    return A, v


def write_vector(filename, x):
    np.savetxt(filename, x, fmt="%.15e")
