import os

try:
    from hypothesis import settings
except ImportError:
    # The pandas and polars tox environments run their tests without hypothesis
    pass
else:
    # Pull requests run the same examples every time, so that a failure comes from the change.
    # The "nightly" profile explores many more, for scheduled and long local runs.
    settings.register_profile("ci", derandomize=True, database=None, print_blob=True)
    settings.register_profile("nightly", max_examples=5_000, print_blob=True)
    # e.g. HYPOTHESIS_PROFILE=nightly pytest tests/test_properties
    settings.load_profile(
        os.environ.get("HYPOTHESIS_PROFILE", "ci" if os.environ.get("CI") else "default")
    )
