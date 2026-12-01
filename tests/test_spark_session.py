"""Tests of the machine-based Spark settings (no Spark started : fast).

Run from the project root :  python -m unittest discover tests
"""

import os
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import spark_session as ss  # noqa: E402

GIB = 1024**3


class ComputeDriverMemoryTest(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch.dict(os.environ, {}, clear=False)
        patcher.start()
        self.addCleanup(patcher.stop)
        os.environ.pop("SPARK_DRIVER_MEMORY", None)

    def test_takes_half_of_the_ram(self):
        self.assertEqual(ss.compute_driver_memory(16 * GIB), "8g")

    def test_rounds_down_odd_sizes(self):
        self.assertEqual(ss.compute_driver_memory(int(15.7 * GIB)), "7g")

    def test_never_below_minimum(self):
        self.assertEqual(ss.compute_driver_memory(2 * GIB), f"{ss.MIN_DRIVER_MEMORY_GB}g")

    def test_never_above_maximum(self):
        self.assertEqual(ss.compute_driver_memory(128 * GIB), f"{ss.MAX_DRIVER_MEMORY_GB}g")

    def test_fallback_when_ram_unknown(self):
        self.assertEqual(ss.compute_driver_memory(None), ss.FALLBACK_DRIVER_MEMORY)

    def test_env_variable_wins(self):
        os.environ["SPARK_DRIVER_MEMORY"] = "3g"
        self.assertEqual(ss.compute_driver_memory(64 * GIB), "3g")


class ComputeShufflePartitionsTest(unittest.TestCase):
    def test_two_per_core(self):
        self.assertEqual(ss.compute_shuffle_partitions(16), 32)
        self.assertEqual(ss.compute_shuffle_partitions(4), 8)

    def test_at_least_one(self):
        self.assertEqual(ss.compute_shuffle_partitions(0), 1)


class DetectTest(unittest.TestCase):
    def test_cores_from_env_variable(self):
        with mock.patch.dict(os.environ, {"SPARK_CORES": "3"}):
            self.assertEqual(ss.detect_cores(), 3)

    def test_cores_detected(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("SPARK_CORES", None)
            self.assertGreaterEqual(ss.detect_cores(), 1)

    def test_ram_detected_on_this_machine(self):
        ram = ss.detect_total_ram_bytes()
        self.assertIsNotNone(ram)
        self.assertGreater(ram, GIB)


class ConfigureHadoopTest(unittest.TestCase):
    @unittest.skipUnless(sys.platform == "win32", "Windows only")
    def test_missing_files_raise_when_required(self):
        with mock.patch.dict(os.environ, {"HADOOP_HOME": r"Z:\does-not-exist"}):
            with self.assertRaises(FileNotFoundError):
                ss.configure_hadoop(required=True)

    @unittest.skipUnless(sys.platform == "win32", "Windows only")
    def test_missing_files_only_warn_when_optional(self):
        with mock.patch.dict(os.environ, {"HADOOP_HOME": r"Z:\does-not-exist"}):
            with self.assertWarns(UserWarning):
                ss.configure_hadoop(required=False)


if __name__ == "__main__":
    unittest.main()
