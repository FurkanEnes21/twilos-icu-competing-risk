"""GRU-D extension for TWILoS-ICU.

Hourly value / observation-mask / time-since-last-observation sequences are
built from raw, time-stamped MIMIC-III and MIMIC-IV chart and laboratory events
and fed to a GRU-D model (Che et al., Sci Rep 2018). The existing aggregated
feature pipeline (academic_full_evaluation.py) is left unchanged.
"""
