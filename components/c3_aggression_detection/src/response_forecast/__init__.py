"""Isolated RCF-Net research experiment; no changes to supported C3 defaults."""

SCHEMA = 'c3_response_forecast_v1'
FORECAST_CLASSES = ('no_contact_within_3s', 'contact_0_1s', 'contact_1_2s', 'contact_2_3s')
VARIANTS = ('stgcn', 'temporal', 'simultaneous', 'no_change', 'pose_only', 'full')
LANGUAGES = ('si', 'ta', 'en')
