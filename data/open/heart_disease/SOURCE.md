# UCI Heart Disease — source and licence

- Source: UCI Machine Learning Repository, dataset 45,
  https://archive.ics.uci.edu/dataset/45/heart+disease (DOI 10.24432/C52P4X).
- Creators: A. Janosi, W. Steinbrunn, M. Pfisterer, R. Detrano. Original study: Detrano et al.,
  Am. J. Cardiol., 1989.
- Licence: Creative Commons Attribution 4.0 International (CC BY 4.0). De-identified public data.
- Accessed 2026-10-15. Files are the unmodified processed 14-attribute versions (sha256):
  - processed.cleveland.data   a74b7efa387bc9d108d7d0115d831fe9b414b29ae7124f331b622b4efa0427c8
  - processed.hungarian.data   d1ad108f785768cd3d7e82dc522e6f5a61eea93cccfb3a46ee8076f73fc3d796
  - processed.switzerland.data 834a405ccf5b66ab4056bb77794adc8df0b7125186454c0a1d002d33c6c3b314
  - processed.va.data          e7c93d8d0d2acdadfa4c5e8de768e2191e7f618b952e29623f1f0d5949ff6b8f
- Preprocessing is done in code (`src/pqfc/data.py`), not in these files. Each source
  institution is one federated hospital. slope, ca and thal are dropped. Zero cholesterol and
  zero resting blood pressure are treated as missing. Missing values are imputed and features
  standardised with federated global statistics.
