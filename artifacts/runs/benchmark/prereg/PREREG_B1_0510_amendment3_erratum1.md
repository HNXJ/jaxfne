# B1 preregistration, amendment 3, erratum 1 (before any scored run)

Status: taken 2026-11-28 by the jaxfne agent, on review of amendment 3 before any scored run; it states two points
amendment 3 (pinned, left as written) leaves implicit. No scored B1 or B2 run exists.

1. Row 3, the reference tool's own receipt: a Brian2 receipt (M1, M2) or a Jaxley receipt (M3) is its own reference;
   it is valid when spikes > 0 and its seed-mean E rate is > 0, and UNKNOWN when it records no rate.
   `b1/b1_harness.py --check-validity` reports it with `reference: self`.
2. Row 2, Jaxley E_L: before amendment 3, `b1/b1_jaxley.py` reported E_L -54.378 mV as Jaxley's `HH_eLeak` default
   and never applied it. The value was a mistaken constant: Jaxley 0.14.0 builds `HH_eLeak` = -54.3 mV (read at
   runtime 2026-11-28), equal to the jaxfne arm. No receipt used -54.378.
