"""
Суммы по кольцу тора на асинхронных операциях — замены RingSum (Sendrecv_replace) из mpi_common.

Все версии складывают вклады в одном и том же порядке (по позиции процесса в кольце), поэтому дают
побитно тот же результат, что RingSum, и процессы одинаково решают, пора ли остановить метод.
"""

import numpy as np
from mpi4py import MPI


class _SlotSum:
    def __init__(self, comm_cart, source, dest, position, size, timer, tag):
        self.comm = comm_cart
        self.source, self.dest = source, dest
        self.position, self.size = position, size
        self.timer = timer
        self.tag = tag
        self.slots = {}
        self.requests = {}

    def _slots(self, n):
        slots = self.slots.get(n)
        if slots is None:
            slots = self.slots[n] = np.empty((self.size, n))
            self._prepare(n, slots)
        return slots

    def _prepare(self, n, slots):
        pass

    def __call__(self, local):
        buf = np.asarray(local, dtype=np.float64).reshape(-1)
        slots = self._slots(buf.size)
        slots[self.position] = buf
        t0 = MPI.Wtime()
        self._exchange(slots)
        self.timer.total += MPI.Wtime() - t0
        return slots.sum(axis=0)

    def free(self):
        for requests in self.requests.values():
            for request in requests:
                request.Free()
        self.requests = {}
        self.slots = {}


class IsendRingSum(_SlotSum):
    def _exchange(self, slots):
        n = slots.shape[1]
        for k in range(1, self.size):
            send = slots[(self.position - k + 1) % self.size]
            recv = slots[(self.position - k) % self.size]
            requests = [
                self.comm.Isend([send, n, MPI.DOUBLE], dest=self.dest, tag=self.tag),
                self.comm.Irecv(
                    [recv, n, MPI.DOUBLE], source=self.source, tag=self.tag
                ),
            ]
            MPI.Request.Waitall(requests)


class PersistentRingSum(_SlotSum):
    """
    То же кольцо на отложенных запросах. Для каждой длины вектора запросы создаются один раз: на шаге k
    отправляется строка slots, принятая на шаге k - 1, а приём идёт в следующую строку — без копирований.
    """

    def _prepare(self, n, slots):
        requests = []
        for k in range(1, self.size):
            send = slots[(self.position - k + 1) % self.size]
            recv = slots[(self.position - k) % self.size]
            requests.append(
                self.comm.Send_init([send, n, MPI.DOUBLE], dest=self.dest, tag=self.tag)
            )
            requests.append(
                self.comm.Recv_init(
                    [recv, n, MPI.DOUBLE], source=self.source, tag=self.tag
                )
            )
        self.requests[n] = requests

    def _exchange(self, slots):
        requests = self.requests[slots.shape[1]]
        for pair in zip(requests[::2], requests[1::2]):
            pair = list(pair)
            MPI.Prequest.Startall(pair)
            MPI.Request.Waitall(pair)


class DirectSum(_SlotSum):
    """
    Без пересылки по цепочке: каждый процесс сразу отправляет свой вклад всем остальным процессам кольца
    и принимает их вклады — 2(size - 1) отложенных запросов запускаются одним Startall. Вместо size - 1
    последовательных задержек — одна; объём пересылок тот же.
    """

    def __init__(self, comm_cart, direction, position, size, timer, tag):
        super().__init__(comm_cart, None, None, position, size, timer, tag)
        self.peers = [comm_cart.Shift(direction, k) for k in range(1, size)]

    def _prepare(self, n, slots):
        own = slots[self.position]
        requests = []
        for k, (source, dest) in enumerate(self.peers, start=1):
            requests.append(
                self.comm.Send_init([own, n, MPI.DOUBLE], dest=dest, tag=self.tag)
            )
            requests.append(
                self.comm.Recv_init(
                    [slots[(self.position - k) % self.size], n, MPI.DOUBLE],
                    source=source,
                    tag=self.tag,
                )
            )
        self.requests[n] = requests

    def _exchange(self, slots):
        requests = self.requests[slots.shape[1]]
        MPI.Prequest.Startall(requests)
        MPI.Request.Waitall(requests)
