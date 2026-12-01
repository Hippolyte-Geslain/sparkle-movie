"""Shared Spark session for the notebooks, sized from the machine it runs on.

Usage in a notebook:
    from spark_session import create_spark_session
    spark = create_spark_session()

The settings are computed at startup (CPU cores, total RAM), so the same code
works on a 4-core / 8 GB laptop and on a 16-core / 32 GB desktop.
Override any of them with an environment variable, without touching the code:
    SPARK_DRIVER_MEMORY=4g      -> memory given to Spark
    SPARK_CORES=4               -> number of cores used by Spark
    HADOOP_HOME=D:\\tools\\hadoop -> folder holding bin\\winutils.exe (Windows)
"""

import ctypes
import os
import sys
import warnings

from pyspark.sql import SparkSession

GIB = 1024**3

# Memory : half of the RAM, so Windows / VS Code / the browser keep the other half
DRIVER_MEMORY_SHARE = 0.5
MIN_DRIVER_MEMORY_GB = 2
MAX_DRIVER_MEMORY_GB = 12  # above that, Java spends more time in garbage collection than it gains
FALLBACK_DRIVER_MEMORY = "4g"  # used when the RAM can't be read

# Partitions : ~2 tasks per core, so a slow task doesn't leave a core idle
PARTITIONS_PER_CORE = 2

DEFAULT_HADOOP_HOME = r"C:\hadoop"
HADOOP_FILES = ("winutils.exe", "hadoop.dll")


# - - - - - - - - - MACHINE DETECTION - - - - - - - - - #
def detect_cores() -> int:
    """Number of CPU cores (logical threads) this process can use."""
    forced = os.environ.get("SPARK_CORES")
    if forced:
        return max(1, int(forced))
    count_cores = getattr(os, "process_cpu_count", os.cpu_count)  # process_cpu_count : Python 3.13+
    return count_cores() or 1


def detect_total_ram_bytes() -> int | None:
    """Total physical RAM in bytes, or None if it can't be read."""
    try:
        if sys.platform == "win32":
            return _windows_total_ram_bytes()
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")  # Linux and macOS
    except (OSError, ValueError, AttributeError):
        return None


def _windows_total_ram_bytes() -> int | None:
    class MemoryStatusEx(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    status = MemoryStatusEx()
    status.dwLength = ctypes.sizeof(MemoryStatusEx)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        return None
    return status.ullTotalPhys


# - - - - - - - - - SETTINGS COMPUTED FROM THE MACHINE - - - - - - - - - #
def compute_driver_memory(total_ram_bytes: int | None) -> str:
    """Spark memory as a JVM size string ("8g"), from the total RAM."""
    forced = os.environ.get("SPARK_DRIVER_MEMORY")
    if forced:
        return forced
    if not total_ram_bytes:
        return FALLBACK_DRIVER_MEMORY
    memory_gb = int(total_ram_bytes / GIB * DRIVER_MEMORY_SHARE)
    memory_gb = min(max(memory_gb, MIN_DRIVER_MEMORY_GB), MAX_DRIVER_MEMORY_GB)
    return f"{memory_gb}g"


def compute_shuffle_partitions(cores: int) -> int:
    """Number of partitions after a shuffle (join, groupBy...). Spark's default is 200."""
    return max(1, cores * PARTITIONS_PER_CORE)


# - - - - - - - - - WINDOWS / HADOOP - - - - - - - - - #
def configure_hadoop(required: bool) -> None:
    """On Windows, Spark needs winutils.exe + hadoop.dll to WRITE files (reading works without).

    required=True  -> raise if they are missing (notebook that saves CSV files)
    required=False -> only warn (notebook that only reads)
    """
    if sys.platform != "win32":
        return

    hadoop_home = os.environ.get("HADOOP_HOME", DEFAULT_HADOOP_HOME)
    hadoop_bin = os.path.join(hadoop_home, "bin")
    missing = [f for f in HADOOP_FILES if not os.path.exists(os.path.join(hadoop_bin, f))]

    if missing:
        message = f"Missing {', '.join(missing)} in {hadoop_bin} : Spark can't write files on Windows"
        if required:
            raise FileNotFoundError(message)
        warnings.warn(message, stacklevel=3)
        return

    os.environ["HADOOP_HOME"] = hadoop_home
    if hadoop_bin not in os.environ["PATH"].split(os.pathsep):
        os.environ["PATH"] = hadoop_bin + os.pathsep + os.environ["PATH"]


# - - - - - - - - - SPARK SESSION - - - - - - - - - #
def create_spark_session(
    app_name: str = "SparkleMovie",
    require_hadoop: bool = False,
    log_level: str = "WARN",
) -> SparkSession:
    """Create the Spark session, sized for the current machine.

    Memory and env variables are read only when the JVM starts : if a session
    already runs in this kernel, it is reused as is -> restart the kernel to apply changes.
    """
    configure_hadoop(required=require_hadoop)
    os.environ["PYSPARK_PYTHON"] = sys.executable  # Python workers use the notebook's Python (.venv)

    if SparkSession.getActiveSession() is not None:
        print("Spark session already running in this kernel : reused (restart the kernel to apply new settings)")

    cores = detect_cores()
    driver_memory = compute_driver_memory(detect_total_ram_bytes())
    shuffle_partitions = compute_shuffle_partitions(cores)

    spark = (
        SparkSession.builder
        .appName(app_name)
        .master(f"local[{cores}]")  # Local mode : driver = executor, one task per core
        .config("spark.driver.memory", driver_memory)
        .config("spark.sql.shuffle.partitions", shuffle_partitions)  # starting value...
        .config("spark.sql.adaptive.enabled", True)  # ...then Spark merges the partitions that are too small
        .config("spark.sql.adaptive.coalescePartitions.enabled", True)
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel(log_level)

    # Values read back from Spark : they show what is really used (even for a reused session)
    sc = spark.sparkContext
    print(
        f"Spark {spark.version} | cores = {sc.defaultParallelism} "
        f"| driver memory = {sc.getConf().get('spark.driver.memory')} "
        f"| shuffle partitions = {spark.conf.get('spark.sql.shuffle.partitions')} | UI : {sc.uiWebUrl}"
    )
    return spark
