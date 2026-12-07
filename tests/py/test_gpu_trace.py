"""TESTING T7.6: the GPU trace summary and the clock choice of SPEC 6 (amendment of 2026-12-06).

scripts/gpu_trace.py reads the CSV that scripts/gpu_trace.sh records with nvidia-smi and the text
of `nvidia-smi -q -d SUPPORTED_CLOCKS`; its parsing, summary and clock choice are pure functions,
checked here on hand-made input whose expected values are worked out in the comments.
"""

from __future__ import annotations

import gpu_trace
import pytest

HEADER = (
    "timestamp, clocks.current.sm [MHz], clocks.current.memory [MHz], temperature.gpu, "
    "power.draw [W], utilization.gpu [%], clocks_event_reasons.active, "
    "clocks_event_reasons_counters.sw_power_cap [us], "
    "clocks_event_reasons_counters.sw_thermal_slowdown [us], "
    "clocks_event_reasons_counters.hw_thermal_slowdown [us], "
    "clocks_event_reasons_counters.hw_power_brake_slowdown [us]"
)

# Five samples 0.5 s apart: idle at boost; busy at 2040 and 1980 MHz; busy and power-capped
# (reason bit 0x4) at 1620 and 1590 MHz while the power-cap counter grows by 0.9 s.
UNLOCKED = [
    "2026/12/06 10:00:00.000, 2040 MHz, 6251 MHz, 45.00, 30.00 W, 0 %, "
    "0x0000000000000001, 100 us, 0 us, 0 us, 0 us",
    "2026/12/06 10:00:00.500, 2040 MHz, 6251 MHz, 50.00, 60.00 W, 100 %, "
    "0x0000000000000000, 100 us, 0 us, 0 us, 0 us",
    "2026/12/06 10:00:01.000, 1980 MHz, 6251 MHz, 60.00, 71.50 W, 95 %, "
    "0x0000000000000000, 100 us, 0 us, 0 us, 0 us",
    "2026/12/06 10:00:01.500, 1620 MHz, 6251 MHz, 70.00, 72.30 W, 100 %, "
    "0x0000000000000004, 400100 us, 0 us, 0 us, 0 us",
    "2026/12/06 10:00:02.000, 1590 MHz, 6251 MHz, 73.00, 72.10 W, 100 %, "
    "0x0000000000000004, 900100 us, 0 us, 0 us, 0 us",
]

# Locked at 1500 MHz: the applications-clocks reason (0x2) is not a throttle reason.
LOCKED = [
    "2026/12/06 11:00:00.000, 1500 MHz, 6251 MHz, 44.00, 25.00 W, 0 %, "
    "0x0000000000000003, 900100 us, 0 us, 0 us, 0 us",
    "2026/12/06 11:00:01.000, 1500 MHz, 6251 MHz, 61.00, 58.20 W, 100 %, "
    "0x0000000000000002, 900100 us, 0 us, 0 us, 0 us",
]

SUPPORTED = """
    Supported Clocks
        Memory                                         : 6251 MHz
            Graphics                                   : 2040 MHz
            Graphics                                   : 2025 MHz
            Graphics                                   : 1530 MHz
            Graphics                                   : 1515 MHz
            Graphics                                   : 1500 MHz
        Memory                                         : 405 MHz
            Graphics                                   : 645 MHz
            Graphics                                   : 210 MHz
"""


def _csv(lines: list[str]) -> str:
    return "\n".join([HEADER, *lines]) + "\n"


def test_parse_reads_every_column():
    samples = gpu_trace.parse(_csv(UNLOCKED))
    assert len(samples) == 5
    last = samples[-1]
    assert last["sm_mhz"] == 1590 and last["mem_mhz"] == 6251
    assert last["temperature_c"] == 73.0 and last["power_w"] == 72.1
    assert last["utilization_pct"] == 100 and last["reasons"] == 0x4
    assert last["sw_power_cap_us"] == 900100 and last["hw_power_brake_slowdown_us"] == 0
    assert samples[1]["t_s"] - samples[0]["t_s"] == pytest.approx(0.5)


def test_summary_of_an_unlocked_trace():
    s = gpu_trace.summarize(gpu_trace.parse(_csv(UNLOCKED)))
    assert s["samples"] == 5 and s["seconds"] == pytest.approx(2.0)
    assert s["sm_mhz"] == {"min": 1590, "median": 1980, "max": 2040}
    # busy = utilization >= 90 %: 2040, 1980, 1620, 1590; median (1620 + 1980) / 2
    assert s["sm_mhz_busy"] == {"samples": 4, "min": 1590, "median": 1800.0, "max": 2040}
    assert s["mem_mhz"] == {"min": 6251, "max": 6251}
    assert s["power_w_max"] == 72.3 and s["temperature_c_max"] == 73.0
    assert s["power_capped_samples"] == 2 and s["throttled_samples"] == 2
    assert s["sm_mhz_median_power_capped"] == 1605.0  # (1620 + 1590) / 2
    assert s["counter_growth_s"] == {
        "sw_power_cap": pytest.approx(0.9),
        "sw_thermal_slowdown": 0.0,
        "hw_thermal_slowdown": 0.0,
        "hw_power_brake_slowdown": 0.0,
    }


def test_summary_of_a_locked_trace():
    s = gpu_trace.summarize(gpu_trace.parse(_csv(LOCKED)))
    assert s["sm_mhz_busy"] == {"samples": 1, "min": 1500, "median": 1500, "max": 1500}
    assert s["power_capped_samples"] == 0 and s["throttled_samples"] == 0
    assert s["sm_mhz_median_power_capped"] is None
    assert s["counter_growth_s"]["sw_power_cap"] == 0.0


def test_summary_of_a_run_recorded_in_two_parts():
    """A run continued after a stop: parts 1 s and 0.5 s long, counters summed within each part.

    Part 1 = UNLOCKED[:3] (no counter growth), part 2 = UNLOCKED[3:] (0.5 s of power cap); the
    jump of 0.4 s between the parts happened while no benchmark ran and is not counted.
    """
    part1 = gpu_trace.parse(_csv(UNLOCKED[:3]))
    part2 = gpu_trace.parse(_csv(UNLOCKED[3:]))
    s = gpu_trace.summarize(part1, part2)
    assert s["parts"] == 2 and s["samples"] == 5
    assert s["seconds"] == pytest.approx(1.0 + 0.5)
    assert s["counter_growth_s"]["sw_power_cap"] == pytest.approx(0.5)
    assert s["sm_mhz"] == {"min": 1590, "median": 1980, "max": 2040}
    assert s["sm_mhz_median_power_capped"] == 1605.0


def test_a_trace_without_samples_is_an_error():
    with pytest.raises(ValueError):
        gpu_trace.summarize(gpu_trace.parse(HEADER + "\n"))


def test_supported_clocks_by_memory_clock():
    assert gpu_trace.parse_supported(SUPPORTED) == {
        6251: [2040, 2025, 1530, 1515, 1500],
        405: [645, 210],
    }


def test_choose_clock_keeps_the_margin():
    graphics = gpu_trace.parse_supported(SUPPORTED)[6251]
    # 0.95 * 1605 = 1524.75: 1530 is above it, 1515 is the highest at or below it
    assert gpu_trace.choose_clock(graphics, 1605.0, 0.95) == 1515
    # 0.95 * 1580 = 1501: 1515 is above it, so 1500
    assert gpu_trace.choose_clock(graphics, 1580.0, 0.95) == 1500
    # "at or below": a supported clock equal to the limit is taken
    assert gpu_trace.choose_clock(graphics, 1515.0, 1.0) == 1515
    assert gpu_trace.choose_clock(graphics, 1514.9, 1.0) == 1500


def test_choose_clock_without_a_candidate_is_an_error():
    with pytest.raises(ValueError):
        gpu_trace.choose_clock([2040, 2025], 1000.0, 0.95)
