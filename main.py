import argparse
import csv
import math
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
from joblib import Parallel, delayed
from PIL import Image


SIZES = [16, 64, 128, 256, 512, 1024, 2048, 4096]
PROCESSES = [1, 2, 4, 6, 8, 12, 16]


def gaussian_kernel(size, sigma):
    ax = np.linspace(-(size // 2), size // 2, size)
    gauss = np.exp(-0.5 * ax**2 / sigma**2)
    kernel = np.outer(gauss, gauss)
    return kernel / np.sum(kernel)


def load_image(path, size=None):
    with Image.open(path) as image:
        image = image.convert("RGB")
        if size is not None:
            image = image.resize((size, size), Image.Resampling.LANCZOS)
        return np.array(image)


def blur_rows(image, start, end, width, kernel, kernel_size):
    result = np.empty((end - start, width, 3), dtype=np.uint8)
    weights = kernel[:, :, None]

    for y in range(start, end):
        for x in range(width):
            pixels = image[y:y+kernel_size, x:x+kernel_size]
            result[y-start, x] = np.round(
                np.sum(pixels * weights, axis=(0, 1))
            )

    return result


def blur(image, kernel, kernel_size, processes, pool=None):
    start = perf_counter()
    height, width = image.shape[:2]
    radius = kernel_size // 2

    # Pridedam krastines eilutes ir stulpelius, kad filtras veiktu ir krastuose.
    padded = np.pad(image, ((radius, radius), (radius, radius), (0, 0)), mode="edge")

    # Dalinam eilutes kuo lygiau, net jei ju skaicius nesidalina is procesu skaiciaus.
    parts = min(processes, height)
    ranges = [(i * height // parts, (i + 1) * height // parts) for i in range(parts)]
    compute_start = perf_counter()

    if processes == 1:
        results = [blur_rows(padded, 0, height, width, kernel, kernel_size)]
    else:
        results = pool(
            delayed(blur_rows)(padded, a, b, width, kernel, kernel_size)
            for a, b in ranges
        )

    compute_end = perf_counter()
    result = np.concatenate(results, axis=0)
    end = perf_counter()

    serial_time = (compute_start - start) + (end - compute_end)
    compute_time = compute_end - compute_start
    return result, end - start, serial_time, compute_time


def run(args):
    image = load_image(args.image, args.size)
    kernel = gaussian_kernel(args.kernel, args.sigma)

    with Parallel(n_jobs=args.processes, backend="loky") as pool:
        result, elapsed, _, _ = blur(image, kernel, args.kernel, args.processes, pool)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(result).save(output)
    print(f"Laikas: {elapsed:.6f} s | Rezultatas: {output}")


def benchmark(args):
    kernel = gaussian_kernel(args.kernel, args.sigma)
    sizes = sorted(set(args.sizes))
    processes = sorted(set([1] + args.processes))
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    baseline = {}

    (output / "settings.txt").write_text(
        f"image={args.image}\nkernel={args.kernel}\nsigma={args.sigma}\n"
        f"sizes={sizes}\nprocesses={processes}\nrepeats={args.repeats}\n",
        encoding="utf-8",
    )

    fields = ["size", "pixels", "processes", "tasks"]
    fields += [f"run_{i + 1}_s" for i in range(args.repeats)]
    fields += ["avg_s", "serial_s", "compute_s", "speedup", "efficiency", "amdahl_speedup"]

    with (output / "results.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()

        for p in processes:
            # Procesus paleidziam pries matavimus ir naudojam visiems rinkiniams.
            with Parallel(n_jobs=p, backend="loky", max_nbytes="1M", mmap_mode="r") as pool:
                if p > 1:
                    # Pirma karta iskvietus joblib, papildomai uztrunka procesu sukurimas, 
                    # biblioteku uzkrovimas ir vykdymo aplinkos paruosimas.
                    warmup = np.zeros((p, 1, 3), dtype=np.uint8)
                    blur(warmup, kernel, args.kernel, p, pool)

                for size in sizes:
                    image = load_image(args.image, size)
                    times, serial, compute = [], [], []

                    for _ in range(args.repeats):
                        result, elapsed, serial_time, compute_time = blur(image, kernel, args.kernel, p, pool)
                        times.append(elapsed)
                        serial.append(serial_time)
                        compute.append(compute_time)

                    average = mean(times)
                    serial_avg = mean(serial)
                    compute_avg = mean(compute)

                    if p == 1:
                        baseline[size] = (average, serial_avg)

                    t1, t_serial = baseline[size]
                    speedup = t1 / average
                    row = {
                        "size": size, "pixels": size * size, "processes": p,
                        "tasks": min(size, p), "avg_s": average,
                        "serial_s": serial_avg, "compute_s": compute_avg,
                        "speedup": speedup, "efficiency": speedup / p,
                        "amdahl_speedup": "",
                    }
                    row.update({f"run_{i + 1}_s": t for i, t in enumerate(times)})

                    if size == sizes[-1]:
                        f = t_serial / t1
                        row["amdahl_speedup"] = 1 / (f + (1 - f) / p)

                    writer.writerow(row)
                    file.flush()
                    rows.append(row)
                    print(f"{size}x{size} | p={p} | {average:.6f} s", flush=True)

    make_plots(rows, sizes, processes, output)

    with (output / "best.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["size", "processes", "avg_s", "speedup", "efficiency"])
        writer.writeheader()
        for size in sizes:
            best = min((row for row in rows if row["size"] == size), key=lambda row: row["avg_s"])
            writer.writerow({key: best[key] for key in writer.fieldnames})

    print(f"Tyrimo rezultatai: {output}")


def make_plots(rows, sizes, processes, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for field, ylabel, filename in [
        ("avg_s", "Vykdymo laikas (s)", "time.png"),
        ("speedup", "Pagreitėjimas (kartais)", "speedup.png"),
        ("efficiency", "Efektyvumas", "efficiency.png"),
    ]:
        plt.figure(figsize=(9, 6))
        for size in sizes:
            data = [row for row in rows if row["size"] == size]
            plt.plot(processes, [row[field] for row in data], marker="o", label=f"{size}x{size}")
        if field == "avg_s":
            plt.yscale("log")
        plt.xticks(processes)
        plt.xlabel("Procesų skaičius")
        plt.ylabel(ylabel)
        plt.grid(alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(output / filename, dpi=150)
        plt.close()

    data = [row for row in rows if row["size"] == sizes[-1]]
    plt.figure(figsize=(8, 5))
    plt.plot(processes, [row["speedup"] for row in data], marker="o", label="Realus")
    plt.plot(processes, [row["amdahl_speedup"] for row in data], marker="o", label="Amdalo dėsnis")
    plt.xticks(processes)
    plt.xlabel("Procesų skaičius")
    plt.ylabel("Pagreitėjimas (kartais)")
    plt.title(f"{sizes[-1]}x{sizes[-1]}")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output / "amdahl.png", dpi=150)
    plt.close()


def test():
    kernel = gaussian_kernel(3, 1.0)
    image = np.full((7, 9, 3), 100, dtype=np.uint8)
    result, *_ = blur(image, kernel, 3, 1)
    assert np.array_equal(image, result)

    image = np.zeros((7, 9, 3), dtype=np.uint8)
    image[3, 4] = (255, 0, 0)
    result, *_ = blur(image, kernel, 3, 1)
    assert result[3, 4, 0] == round(255 * kernel[1, 1])
    assert result[3, 3, 0] == round(255 * kernel[1, 2])
    assert not result[:, :, 1:].any()
    assert result[0, 0, 0] == 0

    image = np.random.default_rng(42).integers(0, 256, (7, 9, 3), dtype=np.uint8)
    kernel = gaussian_kernel(5, 1.0)
    expected, *_ = blur(image, kernel, 5, 1)
    with Parallel(n_jobs=3, backend="loky") as pool:
        actual, *_ = blur(image, kernel, 5, 3, pool)
    assert np.array_equal(expected, actual)
    print("Visi testai pavyko.")


def positive_int(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("Reiksme turi buti teigiama.")
    return value


def add_filter_args(parser):
    parser.add_argument("--kernel", type=positive_int, default=5)
    parser.add_argument("--sigma", type=float, default=1.0)


def main():
    parser = argparse.ArgumentParser(description="Gaussian Blur su joblib")
    commands = parser.add_subparsers(dest="command", required=True)

    run_parser = commands.add_parser("run")
    run_parser.add_argument("image")
    run_parser.add_argument("--size", type=positive_int)
    run_parser.add_argument("--processes", type=positive_int, default=4)
    run_parser.add_argument("--output", default="blurred.png")
    add_filter_args(run_parser)

    bench_parser = commands.add_parser("benchmark")
    bench_parser.add_argument("image")
    bench_parser.add_argument("--sizes", type=positive_int, nargs="+", default=SIZES)
    bench_parser.add_argument("--processes", type=positive_int, nargs="+", default=PROCESSES)
    bench_parser.add_argument("--repeats", type=positive_int, default=3)
    bench_parser.add_argument("--output", default="results")
    add_filter_args(bench_parser)

    commands.add_parser("test")
    args = parser.parse_args()

    if args.command == "test":
        test()
        return

    if args.kernel % 2 == 0 or not math.isfinite(args.sigma) or args.sigma <= 0:
        parser.error("Kernel turi buti nelyginis, sigma - teigiamas.")

    if args.command == "run":
        run(args)
    else:
        if args.repeats < 3:
            parser.error("Tyrimui reikia bent 3 kartojimu.")
        benchmark(args)


if __name__ == "__main__":
    main()
