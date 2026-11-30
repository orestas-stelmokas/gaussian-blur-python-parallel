# Parallel Gaussian Blur

A Python-based image processing project that implements Gaussian Blur and uses multiprocessing to improve performance.

Developed as an engineering project at Kaunas University of Technology (KTU) to investigate the impact of data parallelism on execution time, speedup, and efficiency.

## Features

- Gaussian Blur implementation from scratch without OpenCV.
- RGB image processing using NumPy.
- Parallel processing using Joblib.
- Configurable image resolution, process count, kernel size, and sigma.
- Automated performance benchmarking.
- Speedup, efficiency, and Amdahl's law analysis.
- Automatic correctness tests.
- CSV results and performance graphs.

## Technologies

- Python
- NumPy
- Joblib
- Pillow
- Matplotlib

## How It Works

The image is divided into horizontal sections and distributed among multiple processes. Each process applies the Gaussian filter to its assigned pixels. The processed sections are then combined into a single output image.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install numpy joblib pillow matplotlib
```

## Usage

Apply Gaussian Blur:

```bash
python main.py run image.png --processes 4 --kernel 15 --sigma 3
```

Specify image resolution:

```bash
python main.py run image.png --size 1024 --processes 8
```

Run automated tests:

```bash
python main.py test
```

Run performance benchmarks:

```bash
python main.py benchmark image.png \
  --sizes 16 64 128 256 512 1024 2048 4096 \
  --processes 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 \
  --kernel 15 \
  --sigma 3 \
  --repeats 3 \
  --output results
```

## Benchmark Results

Tests were conducted on an AMD Ryzen 7 7800X3D processor with 8 physical cores and 16 logical threads.

| Image resolution | Best process count | Speedup |
|---|---:|---:|
| 16 × 16 | 1 | 1.00× |
| 64 × 64 | 5 | 2.94× |
| 128 × 128 | 14 | 5.93× |
| 256 × 256 | 16 | 7.54× |
| 512 × 512 | 16 | 8.25× |
| 1024 × 1024 | 16 | 7.71× |
| 2048 × 2048 | 16 | 7.83× |
| 4096 × 4096 | 16 | 7.80× |

The maximum observed speedup was **8.25×**. Processing a 4096 × 4096 image was reduced from approximately 124.54 seconds to 15.96 seconds.

## References

- [Gaussian Smoothing](https://homepages.inf.ed.ac.uk/rbf/HIPR2/gsmooth.htm)
- [Convolution](https://homepages.inf.ed.ac.uk/rbf/HIPR2/convolve.htm)
- [Joblib Documentation](https://joblib.readthedocs.io/en/stable/parallel.html)
- [NumPy Documentation](https://numpy.org/doc/stable/)
