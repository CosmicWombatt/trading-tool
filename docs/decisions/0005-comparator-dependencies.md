# 0005 Phase 2.3 statistics dependencies

Date: 2026-12-30. Status: accepted.

New runtime dependencies for the claim-type comparators (PRD §7, 2.3). All are free and open source. SciPy, statsmodels and arch were already named in the approved stack (ARCHITECTURE.md §2).

- **arch**: stationary bootstrap and automatic block length for overlapping or autocorrelated returns; also has the SPA test, which 2.4 was expected to need and later dropped (PRD §8).
- **statsmodels**: regression with Newey-West errors for state-filter claims.
- **SciPy**: distributions and exact tests used by the two libraries above and by 2.4.
- **NumPy**: arrays and seeded random numbers. It was already installed through Streamlit; it is now declared because our own code imports it.

pandas, already installed through Streamlit, stays an indirect dependency. Our code keeps using Polars and converts only at a library call that needs it.

Using tested libraries was preferred to writing our own bootstrap and Newey-West code, because an error there would silently change what counts as evidence.
