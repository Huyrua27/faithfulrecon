# Input effect of capping the frozen two-stop model

On six previously studied DTU objects, the cap changed 150,873 of 5,068,800 non-anchor pixel coordinates (2.977%). Re-running the 400-update checkpoint recovered the archived 5×5 nodes and the SHA-256 hashes of all 72 full-range PNGs. The capped arm uses the same scalar after support and gamut limiting, with values above 2× set to 2× before multiplication in linear RGB. Pixels at or below that multiplier are exactly equal in floating-point linear RGB and encoded sRGB. All anchors, disconnected and zero-support pixels were preserved.

| Input region | Objects | Pixels | Pixels changed | Full RMSE | Capped RMSE | Capped − full |
|---|---:|---:|---:|---:|---:|---:|
| Full frame | 6/6 | 5,068,800 | 150,873 | 0.104825 | 0.105026 | +0.000201 |
| Recoverably darkened | 6/6 | 1,230,690 | 105,248 | 0.150902 | 0.151815 | +0.000912 |
| Supported, recoverably darkened | 6/6 | 541,191 | 105,248 | 0.164808 | 0.166191 | +0.001382 |
| Raw highlight | 3/6 | 4,338 | 0 | 0.195840 | 0.195840 | +0.000000 |
| Gain above 2× | 6/6 | 155,893 | 150,873 | 0.126655 | 0.125493 | -0.001162 |
| Darkened with gain above 2× | 6/6 | 108,239 | 105,248 | 0.104086 | 0.112017 | +0.007930 |
| Other pixels with gain above 2× | 6/6 | 47,654 | 45,625 | 0.148085 | 0.135597 | -0.012488 |
| Gain at or below 2× | 6/6 | 4,912,907 | 0 | 0.103984 | 0.103984 | +0.000000 |

Within the pixels receiving more than 2× gain, extra brightening reduced error in the target-defined darkened subset and increased error outside it. The size of this region varied from 1,626 to 86,958 pixels per object. Each object contributes one RMSE to each regional mean, so the activated-region mean and the full-frame mean can favor different arms.

Full-frame SSIM was 0.773120 for full range and 0.773565 for the cap. Saturated pixels occupied 0.5405% and 0.4807% respectively. Across changed pixels, the average absolute per-channel difference was 7.68 of 255 code levels.

RMSE pools sRGB channels at the same image coordinates within each object and then averages object scores equally. The counts sum actual pixels across all six objects. The recoverably darkened mask uses raw linear luminance at least 0.005, canonical luminance at least 0.02 and at least twice the raw luminance, and canonical peak channel below 0.99. Raw highlight means any observed raw linear channel is at least 0.95. The hidden light-3 photo supplies scoring only. All 48 prior arm/object/subset RMSE, saturation and count records were checked against these exports. The repeated input scores audit the intervention. New reconstruction seeds supply the subsequent geometry evidence.
