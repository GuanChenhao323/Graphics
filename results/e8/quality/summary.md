Methods: accum64, default, dofgs, gps_pinhole, gs_pinhole, moment, postdof, r2, r4

## Mean over cameras

| effect | variant | method | spp | PSNR | SSIM | LPIPS | FLIP | GPU ms | points |
|---|---|---|---|---|---|---|---|---|---|
| dof16 | baseline | accum64 | 64 | 45.30 | 0.9812 | 0.1655 | 0.0199 | nan | nan |
| dof16 | baseline | dofgs | 1 | 26.38 | 0.9326 | 0.2210 | 0.1367 | nan | nan |
| dof16 | baseline | gs_pinhole | 1 | 21.57 | 0.5197 | 0.5359 | 0.2054 | nan | nan |
| dof16 | baseline | postdof | 1 | 32.38 | 0.9399 | 0.2182 | 0.0871 | nan | nan |
| dof16 | ours | gps_pinhole | 64 | 21.70 | 0.5053 | 0.5671 | 0.2081 | 5.06 | 3.32e+07 |
| dof16 | ours | moment | 64 | 26.84 | 0.8315 | 0.4779 | 0.1188 | 5.12 | 2.93e+07 |
| dof16 | ours | r2 | 64 | 36.20 | 0.8932 | 0.4252 | 0.0515 | 9.36 | 3.48e+07 |
| dof16 | ours | r4 | 64 | 36.16 | 0.8918 | 0.4275 | 0.0511 | 13.07 | 3.52e+07 |
| mbcam48 | baseline | dofgs | 1 | 23.02 | 0.8538 | 0.2329 | 0.1662 | nan | nan |
| mbcam48 | baseline | gs_pinhole | 1 | 18.26 | 0.4084 | 0.5576 | 0.2878 | nan | nan |
| mbcam48 | ours | gps_pinhole | 64 | 18.32 | 0.3949 | 0.5870 | 0.2886 | 5.06 | 3.32e+07 |
| mbcam48 | ours | moment | 64 | 22.76 | 0.7694 | 0.4562 | 0.1577 | 5.07 | 2.84e+07 |
| mbcam48 | ours | r2 | 64 | 36.46 | 0.9032 | 0.3694 | 0.0488 | 8.14 | 3.37e+07 |
| mbcam48 | ours | r4 | 64 | 35.89 | 0.8916 | 0.3839 | 0.0487 | 10.90 | 3.37e+07 |
| pinhole | ours | default | 64 | 35.71 | 0.9621 | 0.1582 | 0.0526 | 5.06 | 3.32e+07 |

## Frame time relative to pinhole (T4 < 2; plan v2 E1/E4 <= 1.15)

| effect | variant | method | spp | ratio |
|---|---|---|---|---|
| dof16 | ours | gps_pinhole | 64 | 1.00 |
| dof16 | ours | moment | 64 | 1.01 |
| dof16 | ours | r2 | 64 | 1.85 |
| dof16 | ours | r4 | 64 | 2.58 |
| mbcam48 | ours | gps_pinhole | 64 | 1.00 |
| mbcam48 | ours | moment | 64 | 1.00 |
| mbcam48 | ours | r2 | 64 | 1.61 |
| mbcam48 | ours | r4 | 64 | 2.15 |

## Crop regions (signed bias = mean(test - ref); lum. bias = opacity-mass proxy, mean Rec.709 luminance difference)

| effect | crop | method | variant | frames | cams | signed bias | RMSE | PSNR | lum. bias |
|---|---|---|---|---|---|---|---|---|---|
| dof16 | backrest | accum64 | baseline | 64 | 1 | +0.0000 | 0.0127 | 37.93 | +0.0000 |
| dof16 | backrest | dofgs | baseline | 1 | 1 | -0.0010 | 0.1076 | 19.36 | -0.0046 |
| dof16 | backrest | gps_pinhole | ours | 64 | 1 | -0.0039 | 0.1499 | 16.48 | -0.0040 |
| dof16 | backrest | gs_pinhole | baseline | 1 | 1 | +0.0009 | 0.1516 | 16.39 | +0.0009 |
| dof16 | backrest | moment | ours | 64 | 1 | +0.0083 | 0.1211 | 18.34 | +0.0036 |
| dof16 | backrest | postdof | baseline | 1 | 1 | +0.0007 | 0.0409 | 27.76 | -0.0015 |
| dof16 | backrest | r2 | ours | 64 | 1 | -0.0059 | 0.0172 | 35.27 | -0.0060 |
| dof16 | backrest | r4 | ours | 64 | 1 | -0.0059 | 0.0173 | 35.23 | -0.0060 |
| dof16 | bike_frame | accum64 | baseline | 64 | 1 | +0.0000 | 0.0051 | 45.83 | +0.0000 |
| dof16 | bike_frame | dofgs | baseline | 1 | 1 | +0.0262 | 0.1055 | 19.54 | +0.0254 |
| dof16 | bike_frame | gps_pinhole | ours | 64 | 1 | -0.0025 | 0.1151 | 18.78 | -0.0027 |
| dof16 | bike_frame | gs_pinhole | baseline | 1 | 1 | +0.0001 | 0.1192 | 18.47 | +0.0001 |
| dof16 | bike_frame | moment | ours | 64 | 1 | +0.0451 | 0.1133 | 18.92 | +0.0442 |
| dof16 | bike_frame | postdof | baseline | 1 | 1 | +0.0102 | 0.0403 | 27.89 | +0.0097 |
| dof16 | bike_frame | r2 | ours | 64 | 1 | -0.0027 | 0.0150 | 36.47 | -0.0028 |
| dof16 | bike_frame | r4 | ours | 64 | 1 | -0.0026 | 0.0153 | 36.28 | -0.0028 |
| dof16 | white_object | accum64 | baseline | 64 | 1 | +0.0008 | 0.0123 | 38.20 | +0.0008 |
| dof16 | white_object | dofgs | baseline | 1 | 1 | +0.1178 | 0.2325 | 12.67 | +0.1142 |
| dof16 | white_object | gps_pinhole | ours | 64 | 1 | -0.0226 | 0.1542 | 16.24 | -0.0228 |
| dof16 | white_object | gs_pinhole | baseline | 1 | 1 | -0.0156 | 0.1537 | 16.26 | -0.0154 |
| dof16 | white_object | moment | ours | 64 | 1 | +0.2528 | 0.3142 | 10.06 | +0.2437 |
| dof16 | white_object | postdof | baseline | 1 | 1 | +0.0214 | 0.0631 | 24.00 | +0.0190 |
| dof16 | white_object | r2 | ours | 64 | 1 | -0.0085 | 0.0180 | 34.89 | -0.0089 |
| dof16 | white_object | r4 | ours | 64 | 1 | -0.0080 | 0.0178 | 34.99 | -0.0083 |
| mbcam48 | backrest | dofgs | baseline | 1 | 1 | +0.0119 | 0.1199 | 18.43 | +0.0101 |
| mbcam48 | backrest | gps_pinhole | ours | 64 | 1 | -0.0021 | 0.1440 | 16.84 | -0.0023 |
| mbcam48 | backrest | gs_pinhole | baseline | 1 | 1 | +0.0027 | 0.1451 | 16.77 | +0.0026 |
| mbcam48 | backrest | moment | ours | 64 | 1 | +0.0202 | 0.1310 | 17.66 | +0.0183 |
| mbcam48 | backrest | r2 | ours | 64 | 1 | -0.0053 | 0.0147 | 36.67 | -0.0053 |
| mbcam48 | backrest | r4 | ours | 64 | 1 | -0.0052 | 0.0159 | 36.00 | -0.0053 |
| mbcam48 | bike_frame | dofgs | baseline | 1 | 1 | +0.1020 | 0.2286 | 12.82 | +0.1013 |
| mbcam48 | bike_frame | gps_pinhole | ours | 64 | 1 | -0.0005 | 0.2261 | 12.92 | -0.0006 |
| mbcam48 | bike_frame | gs_pinhole | baseline | 1 | 1 | +0.0021 | 0.2276 | 12.86 | +0.0022 |
| mbcam48 | bike_frame | moment | ours | 64 | 1 | +0.1291 | 0.2438 | 12.26 | +0.1281 |
| mbcam48 | bike_frame | r2 | ours | 64 | 1 | -0.0026 | 0.0153 | 36.31 | -0.0028 |
| mbcam48 | bike_frame | r4 | ours | 64 | 1 | -0.0026 | 0.0187 | 34.56 | -0.0028 |
| mbcam48 | white_object | dofgs | baseline | 1 | 1 | +0.0521 | 0.1171 | 18.63 | +0.0498 |
| mbcam48 | white_object | gps_pinhole | ours | 64 | 1 | +0.0192 | 0.1593 | 15.96 | +0.0185 |
| mbcam48 | white_object | gs_pinhole | baseline | 1 | 1 | +0.0263 | 0.1605 | 15.89 | +0.0258 |
| mbcam48 | white_object | moment | ours | 64 | 1 | +0.0728 | 0.1362 | 17.31 | +0.0694 |
| mbcam48 | white_object | r2 | ours | 64 | 1 | -0.0075 | 0.0159 | 35.97 | -0.0081 |
| mbcam48 | white_object | r4 | ours | 64 | 1 | -0.0077 | 0.0173 | 35.23 | -0.0083 |
| pinhole | backrest | default | ours | 64 | 1 | -0.0047 | 0.0145 | 36.74 | -0.0048 |
| pinhole | bike_frame | default | ours | 64 | 1 | -0.0026 | 0.0194 | 34.24 | -0.0028 |
| pinhole | white_object | default | ours | 64 | 1 | -0.0070 | 0.0173 | 35.24 | -0.0074 |
