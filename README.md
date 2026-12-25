# Лабораторная работа № 12

## Гибридное программирование. Часть 1: MPI + OpenMP на Python

| Студент | Группа | Дисциплина |
|---|---|---|
| Душин Александр Владимирович | ПИН-м-о-26-1 | Параллельные вычисления |

Умножение матрицы на вектор и метод сопряжённых градиентов (программа 3-2) в гибридном режиме: между
процессами — MPI, внутри процесса `numpy.dot` считает многопоточный OpenBLAS. Сравнение с чистым MPI при одном
и том же числе ядер, влияние числа потоков и привязки процессов к ядрам, сравнение с тором на отложенных
запросах (пример 12-2). Отчёт: [report.md](report.md).

Часть 2 — то же на C с OpenMP и MS-MPI: в отдельном репозитории [DushinAV_Parallel12_2](https://github.com/MrPlatynum/DushinAV_Parallel12_2).

## Установка

Windows (MPI ставится в виртуальное окружение пакетом Intel MPI `impi-rt` из `requirements-dev.txt`):

```bat
py -3.13 -m venv .venv
.venv\Scripts\pip install -r requirements.txt -r requirements-dev.txt
set PATH=%CD%\.venv\Library\bin;%CD%\.venv\Scripts;%PATH%
```

В PowerShell последняя строка выглядит так:

```powershell
$env:PATH = "$PWD\.venv\Library\bin;$PWD\.venv\Scripts;$env:PATH"
```

Linux / WSL2:

```bash
sudo apt install openmpi-bin libopenmpi-dev
python3 -m pip install -r requirements.txt -r requirements-dev.txt
```

## Запуск

Команды выполняются из каталога `lab12_1/`. Число потоков задаётся переменной `OMP_NUM_THREADS`, привязка
процесса к стольким логическим процессорам, сколько у него потоков, — `I_MPI_PIN_DOMAIN=omp` (Intel MPI;
в Open MPI — `--map-by slot:PE=<потоки> --bind-to core`).

### Часть 1: гибридное умножение матрицы на вектор

```bash
mpiexec -n 4 -genv OMP_NUM_THREADS 1 python src/matvec_hybrid.py
mpiexec -n 2 -genv OMP_NUM_THREADS 3 -genv I_MPI_PIN_DOMAIN omp python src/matvec_hybrid.py --M 12000 --N 8000
```

Каждый процесс генерирует свои строки матрицы, умножает их на вектор и отдаёт часть результата процессу 0
(`Gatherv`). Программа печатает число потоков у каждого процесса и время умножения; при $MN \le 4 \cdot 10^6$
процесс 0 сверяет результат с `numpy.dot` по всей матрице.

### Часть 2: гибридный метод сопряжённых градиентов

```bash
mpiexec -n 4 -genv OMP_NUM_THREADS 1 python src/cg_hybrid.py
mpiexec -n 1 -genv OMP_NUM_THREADS 6 python src/cg_hybrid.py
mpiexec -n 2 -genv OMP_NUM_THREADS 3 -genv I_MPI_PIN_DOMAIN omp python src/cg_hybrid.py --M 12000 --N 8000 --maxiter 50
mpiexec -n 4 -genv OMP_NUM_THREADS 3 -genv I_MPI_PIN_DOMAIN omp python src/cg_cart.py --sums persistent
```

`cg_hybrid.py` по умолчанию решает систему 1000×500 из ЛР3 (`data/cg`) и сверяет ответ с `numpy.linalg.lstsq`;
с `--M`, `--N` — синтетическую систему, которую процессы генерируют по частям. `cg_cart.py` — тор с отложенными
запросами из ЛР11 (пример 12-2), число процессов — полный квадрат.

### Slurm

Скрипты в `slurm/` написаны для узлов «Ломоносова-2» из лекции 13 (14 ядер на узел): `hybrid.sh` — процесс
на узел и 14 потоков, `pure_mpi.sh` — 14 процессов на узел по потоку, `mixed.sh` — 2 процесса по 7 потоков,
`torus.sh` — пример 12-2, `sweep.sh` — серия на 1, 2, 4, 8, 15 узлах. Доступа к кластеру не было, поэтому они
не запускались; на ноутбуке то же самое делают ключи `-n` и `-genv` у `mpiexec`.

## Проверка

```bash
mpiexec -n 1 -genv OMP_NUM_THREADS 4 python scripts/check.py
mpiexec -n 3 -genv OMP_NUM_THREADS 2 -genv I_MPI_PIN_DOMAIN omp python scripts/check.py
mpiexec -n 4 -genv OMP_NUM_THREADS 3 -genv I_MPI_PIN_DOMAIN omp python scripts/check.py
mpiexec -n 9 -genv OMP_NUM_THREADS 1 python scripts/check.py 1000 700
```

Проверяется, что у каждого процесса столько потоков, сколько задано, что гибридное `A x` совпадает с
`numpy.dot`, что МСГ совпадает с `lstsq` на `data/cg` и на синтетической системе, что решение почти не зависит
от числа потоков и что тор (при полном квадрате процессов) даёт то же решение.

## Замеры

```bash
python scripts/benchmark.py
python scripts/analyze.py
```

`benchmark.py` (около 15 минут; на время замеров лучше закрыть тяжёлые программы) запускает `threads` — один
процесс, 1–12 потоков, — и `configs` — все разбиения $p \times t$ на 1, 2, 4, 6 и 12 логических процессоров,
тор и привязку по умолчанию; отдельный эксперимент — `python scripts/benchmark.py threads`.
`analyze.py` строит `report/*.png` и `report/*.csv` по `report/raw/*.json`.
