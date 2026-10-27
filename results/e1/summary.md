Methods: default, moment, r1, r2, r4

## Mean over cameras

| effect | variant | method | spp | PSNR | SSIM | LPIPS | FLIP | GPU ms | points |
|---|---|---|---|---|---|---|---|---|---|
| dof16 | ours | moment | 1 | 18.15 | 0.1866 | 0.8374 | 0.1996 | 7.90 | 2.93e+07 |
| dof16 | ours | moment | 4 | 22.72 | 0.3902 | 0.7246 | 0.1429 | 7.91 | 2.93e+07 |
| dof16 | ours | moment | 16 | 25.62 | 0.6484 | 0.5918 | 0.1243 | 7.92 | 2.93e+07 |
| dof16 | ours | moment | 64 | 26.84 | 0.8316 | 0.4781 | 0.1188 | 8.22 | 2.93e+07 |
| dof16 | ours | r1 | 1 | 17.05 | 0.1837 | 0.8168 | 0.2632 | 8.44 | 3.36e+07 |
| dof16 | ours | r1 | 4 | 22.73 | 0.3739 | 0.7213 | 0.1625 | 8.52 | 3.41e+07 |
| dof16 | ours | r1 | 16 | 28.63 | 0.6540 | 0.5802 | 0.1041 | 8.51 | 3.41e+07 |
| dof16 | ours | r1 | 64 | 34.25 | 0.8651 | 0.4403 | 0.0703 | 8.48 | 3.4e+07 |
| dof16 | ours | r2 | 1 | 18.68 | 0.1938 | 0.8322 | 0.2003 | 14.93 | 3.48e+07 |
| dof16 | ours | r2 | 4 | 24.67 | 0.4202 | 0.7145 | 0.1134 | 14.97 | 3.49e+07 |
| dof16 | ours | r2 | 16 | 30.42 | 0.6943 | 0.5682 | 0.0742 | 14.95 | 3.48e+07 |
| dof16 | ours | r2 | 64 | 35.73 | 0.8867 | 0.4315 | 0.0563 | 14.91 | 3.47e+07 |
| dof16 | ours | r4 | 1 | 18.26 | 0.1810 | 0.8376 | 0.1767 | 32.65 | 3.53e+07 |
| dof16 | ours | r4 | 4 | 24.16 | 0.3946 | 0.7279 | 0.0994 | 32.71 | 3.53e+07 |
| dof16 | ours | r4 | 16 | 30.23 | 0.6802 | 0.5805 | 0.0645 | 32.59 | 3.52e+07 |
| dof16 | ours | r4 | 64 | 35.65 | 0.8805 | 0.4432 | 0.0517 | 32.66 | 3.52e+07 |
| dof4 | ours | moment | 1 | 18.96 | 0.3016 | 0.7112 | 0.1742 | 8.13 | 3.08e+07 |
| dof4 | ours | moment | 4 | 24.36 | 0.5511 | 0.5850 | 0.1095 | 8.13 | 3.08e+07 |
| dof4 | ours | moment | 16 | 28.81 | 0.7823 | 0.4645 | 0.0850 | 8.13 | 3.08e+07 |
| dof4 | ours | moment | 64 | 31.64 | 0.9069 | 0.3343 | 0.0768 | 8.13 | 3.08e+07 |
| dof4 | ours | r1 | 1 | 18.33 | 0.2913 | 0.6888 | 0.2040 | 8.43 | 3.34e+07 |
| dof4 | ours | r1 | 4 | 23.97 | 0.5234 | 0.5736 | 0.1196 | 8.44 | 3.34e+07 |
| dof4 | ours | r1 | 16 | 29.98 | 0.7843 | 0.4486 | 0.0784 | 9.01 | 3.34e+07 |
| dof4 | ours | r1 | 64 | 35.61 | 0.9267 | 0.3199 | 0.0560 | 8.42 | 3.34e+07 |
| dof4 | ours | r2 | 1 | 18.99 | 0.3024 | 0.7003 | 0.1791 | 14.29 | 3.35e+07 |
| dof4 | ours | r2 | 4 | 24.91 | 0.5590 | 0.5812 | 0.1012 | 14.31 | 3.35e+07 |
| dof4 | ours | r2 | 16 | 30.66 | 0.8019 | 0.4562 | 0.0675 | 15.15 | 3.35e+07 |
| dof4 | ours | r2 | 64 | 36.03 | 0.9342 | 0.3197 | 0.0523 | 14.31 | 3.35e+07 |
| dof4 | ours | r4 | 1 | 18.79 | 0.2905 | 0.7110 | 0.1734 | 30.63 | 3.36e+07 |
| dof4 | ours | r4 | 4 | 24.43 | 0.5368 | 0.5923 | 0.0983 | 30.66 | 3.36e+07 |
| dof4 | ours | r4 | 16 | 30.22 | 0.7856 | 0.4710 | 0.0648 | 30.62 | 3.36e+07 |
| dof4 | ours | r4 | 64 | 35.71 | 0.9284 | 0.3339 | 0.0515 | 30.60 | 3.36e+07 |
| dof8 | ours | moment | 1 | 18.62 | 0.2395 | 0.7804 | 0.1853 | 8.03 | 3.02e+07 |
| dof8 | ours | moment | 4 | 23.67 | 0.4664 | 0.6557 | 0.1234 | 8.04 | 3.02e+07 |
| dof8 | ours | moment | 16 | 27.40 | 0.7143 | 0.5292 | 0.1017 | 8.03 | 3.02e+07 |
| dof8 | ours | moment | 64 | 29.32 | 0.8696 | 0.4244 | 0.0949 | 8.04 | 3.02e+07 |
| dof8 | ours | r1 | 1 | 17.73 | 0.2287 | 0.7566 | 0.2328 | 8.46 | 3.36e+07 |
| dof8 | ours | r1 | 4 | 23.60 | 0.4554 | 0.6414 | 0.1380 | 8.45 | 3.36e+07 |
| dof8 | ours | r1 | 16 | 29.15 | 0.7145 | 0.5085 | 0.0924 | 8.45 | 3.36e+07 |
| dof8 | ours | r1 | 64 | 34.80 | 0.8945 | 0.3794 | 0.0639 | 8.43 | 3.36e+07 |
| dof8 | ours | r2 | 1 | 18.96 | 0.2499 | 0.7663 | 0.1860 | 14.46 | 3.37e+07 |
| dof8 | ours | r2 | 4 | 24.59 | 0.4782 | 0.6488 | 0.1151 | 14.55 | 3.39e+07 |
| dof8 | ours | r2 | 16 | 30.64 | 0.7477 | 0.5106 | 0.0693 | 14.54 | 3.39e+07 |
| dof8 | ours | r2 | 64 | 35.91 | 0.9114 | 0.3869 | 0.0544 | 14.52 | 3.39e+07 |
| dof8 | ours | r4 | 1 | 18.66 | 0.2336 | 0.7815 | 0.1718 | 31.38 | 3.41e+07 |
| dof8 | ours | r4 | 4 | 24.53 | 0.4688 | 0.6604 | 0.0963 | 31.36 | 3.41e+07 |
| dof8 | ours | r4 | 16 | 30.38 | 0.7360 | 0.5211 | 0.0641 | 31.34 | 3.41e+07 |
| dof8 | ours | r4 | 64 | 35.82 | 0.9068 | 0.3958 | 0.0508 | 31.34 | 3.41e+07 |
| mbcam16 | ours | moment | 1 | 18.32 | 0.2435 | 0.7523 | 0.1942 | 7.96 | 2.99e+07 |
| mbcam16 | ours | moment | 4 | 22.74 | 0.4764 | 0.6321 | 0.1384 | 7.95 | 2.99e+07 |
| mbcam16 | ours | moment | 16 | 25.43 | 0.7121 | 0.4926 | 0.1194 | 8.27 | 2.99e+07 |
| mbcam16 | ours | moment | 64 | 26.52 | 0.8439 | 0.3651 | 0.1133 | 7.95 | 2.99e+07 |
| mbcam16 | ours | r1 | 1 | 17.33 | 0.2293 | 0.7299 | 0.2450 | 8.62 | 3.34e+07 |
| mbcam16 | ours | r1 | 4 | 24.12 | 0.4967 | 0.6209 | 0.1255 | 8.60 | 3.34e+07 |
| mbcam16 | ours | r1 | 16 | 30.09 | 0.7629 | 0.4707 | 0.0730 | 9.13 | 3.34e+07 |
| mbcam16 | ours | r1 | 64 | 35.06 | 0.9176 | 0.3166 | 0.0620 | 8.60 | 3.34e+07 |
| mbcam16 | ours | r2 | 1 | 19.11 | 0.2612 | 0.7439 | 0.1711 | 14.71 | 3.34e+07 |
| mbcam16 | ours | r2 | 4 | 25.07 | 0.5255 | 0.6145 | 0.0944 | 14.73 | 3.34e+07 |
| mbcam16 | ours | r2 | 16 | 30.93 | 0.7852 | 0.4606 | 0.0635 | 14.71 | 3.34e+07 |
| mbcam16 | ours | r2 | 64 | 36.26 | 0.9291 | 0.3103 | 0.0510 | 14.71 | 3.34e+07 |
| mbcam16 | ours | r4 | 1 | 18.94 | 0.2595 | 0.7440 | 0.1632 | 31.73 | 3.34e+07 |
| mbcam16 | ours | r4 | 4 | 25.02 | 0.5219 | 0.6159 | 0.0918 | 31.75 | 3.34e+07 |
| mbcam16 | ours | r4 | 16 | 30.74 | 0.7794 | 0.4689 | 0.0616 | 31.74 | 3.34e+07 |
| mbcam16 | ours | r4 | 64 | 35.78 | 0.9231 | 0.3259 | 0.0501 | 31.70 | 3.34e+07 |
| mbcam48 | ours | moment | 1 | 17.23 | 0.1681 | 0.8209 | 0.2249 | 7.74 | 2.84e+07 |
| mbcam48 | ours | moment | 4 | 20.59 | 0.3634 | 0.7150 | 0.1775 | 7.74 | 2.84e+07 |
| mbcam48 | ours | moment | 16 | 22.21 | 0.6071 | 0.5829 | 0.1623 | 7.74 | 2.84e+07 |
| mbcam48 | ours | moment | 64 | 22.76 | 0.7694 | 0.4565 | 0.1577 | 7.73 | 2.84e+07 |
| mbcam48 | ours | r1 | 1 | 16.47 | 0.1679 | 0.7965 | 0.2876 | 8.64 | 3.37e+07 |
| mbcam48 | ours | r1 | 4 | 21.90 | 0.3743 | 0.6917 | 0.1898 | 8.65 | 3.37e+07 |
| mbcam48 | ours | r1 | 16 | 28.29 | 0.6626 | 0.5547 | 0.1100 | 8.65 | 3.37e+07 |
| mbcam48 | ours | r1 | 64 | 33.98 | 0.8706 | 0.4007 | 0.0723 | 8.65 | 3.37e+07 |
| mbcam48 | ours | r2 | 1 | 18.92 | 0.1981 | 0.8034 | 0.1857 | 14.95 | 3.37e+07 |
| mbcam48 | ours | r2 | 4 | 24.68 | 0.4250 | 0.6876 | 0.1115 | 14.95 | 3.37e+07 |
| mbcam48 | ours | r2 | 16 | 30.49 | 0.7074 | 0.5321 | 0.0716 | 14.97 | 3.37e+07 |
| mbcam48 | ours | r2 | 64 | 36.05 | 0.8974 | 0.3731 | 0.0528 | 14.96 | 3.37e+07 |
| mbcam48 | ours | r4 | 1 | 18.70 | 0.1874 | 0.8061 | 0.1654 | 32.61 | 3.37e+07 |
| mbcam48 | ours | r4 | 4 | 24.51 | 0.4105 | 0.6899 | 0.0915 | 32.62 | 3.37e+07 |
| mbcam48 | ours | r4 | 16 | 30.42 | 0.6985 | 0.5400 | 0.0612 | 32.59 | 3.37e+07 |
| mbcam48 | ours | r4 | 64 | 35.91 | 0.8917 | 0.3836 | 0.0489 | 32.59 | 3.37e+07 |
| mbobj32 | ours | moment | 1 | 19.34 | 0.4278 | 0.6067 | 0.1595 | 8.43 | 3.29e+07 |
| mbobj32 | ours | moment | 4 | 24.92 | 0.6896 | 0.4699 | 0.0937 | 8.42 | 3.29e+07 |
| mbobj32 | ours | moment | 16 | 29.80 | 0.8739 | 0.3113 | 0.0675 | 8.93 | 3.29e+07 |
| mbobj32 | ours | moment | 64 | 33.24 | 0.9547 | 0.1675 | 0.0583 | 8.41 | 3.29e+07 |
| mbobj32 | ours | r1 | 1 | 19.22 | 0.4275 | 0.6060 | 0.1631 | 9.48 | 3.32e+07 |
| mbobj32 | ours | r1 | 4 | 25.12 | 0.6911 | 0.4692 | 0.0932 | 9.48 | 3.32e+07 |
| mbobj32 | ours | r1 | 16 | 30.80 | 0.8777 | 0.3094 | 0.0640 | 10.07 | 3.32e+07 |
| mbobj32 | ours | r1 | 64 | 35.68 | 0.9606 | 0.1626 | 0.0531 | 9.48 | 3.32e+07 |
| mbobj32 | ours | r2 | 1 | 19.46 | 0.4299 | 0.6054 | 0.1572 | 10.87 | 3.32e+07 |
| mbobj32 | ours | r2 | 4 | 25.31 | 0.6937 | 0.4677 | 0.0896 | 10.89 | 3.32e+07 |
| mbobj32 | ours | r2 | 16 | 30.91 | 0.8791 | 0.3087 | 0.0626 | 10.88 | 3.32e+07 |
| mbobj32 | ours | r2 | 64 | 35.73 | 0.9609 | 0.1626 | 0.0526 | 10.87 | 3.32e+07 |
| mbobj32 | ours | r4 | 1 | 19.45 | 0.4301 | 0.6058 | 0.1567 | 13.74 | 3.32e+07 |
| mbobj32 | ours | r4 | 4 | 25.28 | 0.6928 | 0.4676 | 0.0892 | 13.75 | 3.32e+07 |
| mbobj32 | ours | r4 | 16 | 30.91 | 0.8789 | 0.3091 | 0.0621 | 14.55 | 3.32e+07 |
| mbobj32 | ours | r4 | 64 | 35.71 | 0.9607 | 0.1631 | 0.0525 | 13.75 | 3.32e+07 |
| pinhole | ours | default | 1 | 19.50 | 0.4375 | 0.5995 | 0.1564 | 8.45 | 3.32e+07 |
| pinhole | ours | default | 4 | 25.34 | 0.7008 | 0.4618 | 0.0892 | 8.44 | 3.32e+07 |
| pinhole | ours | default | 16 | 30.95 | 0.8829 | 0.3019 | 0.0622 | 9.04 | 3.32e+07 |
| pinhole | ours | default | 64 | 35.72 | 0.9622 | 0.1579 | 0.0526 | 8.44 | 3.32e+07 |

## Frame time relative to pinhole (T4 < 2; plan v2 E1/E4 <= 1.15)

| effect | variant | method | spp | ratio |
|---|---|---|---|---|
| dof16 | ours | moment | 1 | 0.94 |
| dof16 | ours | moment | 4 | 0.94 |
| dof16 | ours | moment | 16 | 0.88 |
| dof16 | ours | moment | 64 | 0.97 |
| dof16 | ours | r1 | 1 | 1.00 |
| dof16 | ours | r1 | 4 | 1.01 |
| dof16 | ours | r1 | 16 | 0.94 |
| dof16 | ours | r1 | 64 | 1.01 |
| dof16 | ours | r2 | 1 | 1.77 |
| dof16 | ours | r2 | 4 | 1.77 |
| dof16 | ours | r2 | 16 | 1.65 |
| dof16 | ours | r2 | 64 | 1.77 |
| dof16 | ours | r4 | 1 | 3.86 |
| dof16 | ours | r4 | 4 | 3.87 |
| dof16 | ours | r4 | 16 | 3.60 |
| dof16 | ours | r4 | 64 | 3.87 |
| dof4 | ours | moment | 1 | 0.96 |
| dof4 | ours | moment | 4 | 0.96 |
| dof4 | ours | moment | 16 | 0.90 |
| dof4 | ours | moment | 64 | 0.96 |
| dof4 | ours | r1 | 1 | 1.00 |
| dof4 | ours | r1 | 4 | 1.00 |
| dof4 | ours | r1 | 16 | 1.00 |
| dof4 | ours | r1 | 64 | 1.00 |
| dof4 | ours | r2 | 1 | 1.69 |
| dof4 | ours | r2 | 4 | 1.70 |
| dof4 | ours | r2 | 16 | 1.68 |
| dof4 | ours | r2 | 64 | 1.70 |
| dof4 | ours | r4 | 1 | 3.63 |
| dof4 | ours | r4 | 4 | 3.63 |
| dof4 | ours | r4 | 16 | 3.39 |
| dof4 | ours | r4 | 64 | 3.63 |
| dof8 | ours | moment | 1 | 0.95 |
| dof8 | ours | moment | 4 | 0.95 |
| dof8 | ours | moment | 16 | 0.89 |
| dof8 | ours | moment | 64 | 0.95 |
| dof8 | ours | r1 | 1 | 1.00 |
| dof8 | ours | r1 | 4 | 1.00 |
| dof8 | ours | r1 | 16 | 0.93 |
| dof8 | ours | r1 | 64 | 1.00 |
| dof8 | ours | r2 | 1 | 1.71 |
| dof8 | ours | r2 | 4 | 1.72 |
| dof8 | ours | r2 | 16 | 1.61 |
| dof8 | ours | r2 | 64 | 1.72 |
| dof8 | ours | r4 | 1 | 3.71 |
| dof8 | ours | r4 | 4 | 3.71 |
| dof8 | ours | r4 | 16 | 3.47 |
| dof8 | ours | r4 | 64 | 3.71 |
| mbcam16 | ours | moment | 1 | 0.94 |
| mbcam16 | ours | moment | 4 | 0.94 |
| mbcam16 | ours | moment | 16 | 0.91 |
| mbcam16 | ours | moment | 64 | 0.94 |
| mbcam16 | ours | r1 | 1 | 1.02 |
| mbcam16 | ours | r1 | 4 | 1.02 |
| mbcam16 | ours | r1 | 16 | 1.01 |
| mbcam16 | ours | r1 | 64 | 1.02 |
| mbcam16 | ours | r2 | 1 | 1.74 |
| mbcam16 | ours | r2 | 4 | 1.74 |
| mbcam16 | ours | r2 | 16 | 1.63 |
| mbcam16 | ours | r2 | 64 | 1.74 |
| mbcam16 | ours | r4 | 1 | 3.76 |
| mbcam16 | ours | r4 | 4 | 3.76 |
| mbcam16 | ours | r4 | 16 | 3.51 |
| mbcam16 | ours | r4 | 64 | 3.76 |
| mbcam48 | ours | moment | 1 | 0.92 |
| mbcam48 | ours | moment | 4 | 0.92 |
| mbcam48 | ours | moment | 16 | 0.86 |
| mbcam48 | ours | moment | 64 | 0.92 |
| mbcam48 | ours | r1 | 1 | 1.02 |
| mbcam48 | ours | r1 | 4 | 1.02 |
| mbcam48 | ours | r1 | 16 | 0.96 |
| mbcam48 | ours | r1 | 64 | 1.03 |
| mbcam48 | ours | r2 | 1 | 1.77 |
| mbcam48 | ours | r2 | 4 | 1.77 |
| mbcam48 | ours | r2 | 16 | 1.66 |
| mbcam48 | ours | r2 | 64 | 1.77 |
| mbcam48 | ours | r4 | 1 | 3.86 |
| mbcam48 | ours | r4 | 4 | 3.86 |
| mbcam48 | ours | r4 | 16 | 3.60 |
| mbcam48 | ours | r4 | 64 | 3.86 |
| mbobj32 | ours | moment | 1 | 1.00 |
| mbobj32 | ours | moment | 4 | 1.00 |
| mbobj32 | ours | moment | 16 | 0.99 |
| mbobj32 | ours | moment | 64 | 1.00 |
| mbobj32 | ours | r1 | 1 | 1.12 |
| mbobj32 | ours | r1 | 4 | 1.12 |
| mbobj32 | ours | r1 | 16 | 1.11 |
| mbobj32 | ours | r1 | 64 | 1.12 |
| mbobj32 | ours | r2 | 1 | 1.29 |
| mbobj32 | ours | r2 | 4 | 1.29 |
| mbobj32 | ours | r2 | 16 | 1.20 |
| mbobj32 | ours | r2 | 64 | 1.29 |
| mbobj32 | ours | r4 | 1 | 1.63 |
| mbobj32 | ours | r4 | 4 | 1.63 |
| mbobj32 | ours | r4 | 16 | 1.61 |
| mbobj32 | ours | r4 | 64 | 1.63 |

## Crop regions (signed bias = mean(test - ref); lum. bias = opacity-mass proxy, mean Rec.709 luminance difference)

| effect | crop | method | variant | frames | cams | signed bias | RMSE | PSNR | lum. bias |
|---|---|---|---|---|---|---|---|---|---|
| dof16 | backrest | moment | ours | 1 | 1 | +0.0084 | 0.1695 | 15.42 | +0.0038 |
| dof16 | backrest | moment | ours | 4 | 1 | +0.0082 | 0.1344 | 17.43 | +0.0035 |
| dof16 | backrest | moment | ours | 16 | 1 | +0.0082 | 0.1239 | 18.14 | +0.0036 |
| dof16 | backrest | moment | ours | 64 | 1 | +0.0082 | 0.1211 | 18.33 | +0.0036 |
| dof16 | backrest | r1 | ours | 1 | 1 | -0.0081 | 0.1733 | 15.23 | -0.0079 |
| dof16 | backrest | r1 | ours | 4 | 1 | -0.0068 | 0.0841 | 21.51 | -0.0067 |
| dof16 | backrest | r1 | ours | 16 | 1 | -0.0060 | 0.0435 | 27.22 | -0.0067 |
| dof16 | backrest | r1 | ours | 64 | 1 | -0.0063 | 0.0233 | 32.66 | -0.0064 |
| dof16 | backrest | r2 | ours | 1 | 1 | -0.0070 | 0.1195 | 18.45 | -0.0065 |
| dof16 | backrest | r2 | ours | 4 | 1 | -0.0059 | 0.0580 | 24.74 | -0.0061 |
| dof16 | backrest | r2 | ours | 16 | 1 | -0.0059 | 0.0324 | 29.79 | -0.0059 |
| dof16 | backrest | r2 | ours | 64 | 1 | -0.0061 | 0.0214 | 33.39 | -0.0062 |
| dof16 | backrest | r4 | ours | 1 | 1 | -0.0067 | 0.1252 | 18.04 | -0.0067 |
| dof16 | backrest | r4 | ours | 4 | 1 | -0.0059 | 0.0626 | 24.07 | -0.0062 |
| dof16 | backrest | r4 | ours | 16 | 1 | -0.0060 | 0.0342 | 29.33 | -0.0062 |
| dof16 | backrest | r4 | ours | 64 | 1 | -0.0058 | 0.0188 | 34.51 | -0.0059 |
| dof16 | bike_frame | moment | ours | 1 | 1 | +0.0422 | 0.1684 | 15.47 | +0.0412 |
| dof16 | bike_frame | moment | ours | 4 | 1 | +0.0422 | 0.1259 | 18.00 | +0.0413 |
| dof16 | bike_frame | moment | ours | 16 | 1 | +0.0424 | 0.1127 | 18.96 | +0.0415 |
| dof16 | bike_frame | moment | ours | 64 | 1 | +0.0425 | 0.1092 | 19.24 | +0.0416 |
| dof16 | bike_frame | r1 | ours | 1 | 1 | -0.0025 | 0.1873 | 14.55 | -0.0027 |
| dof16 | bike_frame | r1 | ours | 4 | 1 | -0.0037 | 0.0838 | 21.54 | -0.0040 |
| dof16 | bike_frame | r1 | ours | 16 | 1 | -0.0030 | 0.0410 | 27.74 | -0.0032 |
| dof16 | bike_frame | r1 | ours | 64 | 1 | -0.0023 | 0.0268 | 31.44 | -0.0024 |
| dof16 | bike_frame | r2 | ours | 1 | 1 | -0.0020 | 0.1332 | 17.51 | -0.0021 |
| dof16 | bike_frame | r2 | ours | 4 | 1 | -0.0033 | 0.0675 | 23.41 | -0.0036 |
| dof16 | bike_frame | r2 | ours | 16 | 1 | -0.0023 | 0.0331 | 29.60 | -0.0025 |
| dof16 | bike_frame | r2 | ours | 64 | 1 | -0.0026 | 0.0164 | 35.68 | -0.0027 |
| dof16 | bike_frame | r4 | ours | 1 | 1 | -0.0028 | 0.1498 | 16.49 | -0.0030 |
| dof16 | bike_frame | r4 | ours | 4 | 1 | -0.0028 | 0.0654 | 23.69 | -0.0030 |
| dof16 | bike_frame | r4 | ours | 16 | 1 | -0.0024 | 0.0325 | 29.77 | -0.0025 |
| dof16 | bike_frame | r4 | ours | 64 | 1 | -0.0026 | 0.0168 | 35.50 | -0.0027 |
| dof16 | white_object | moment | ours | 1 | 1 | +0.1461 | 0.2735 | 11.26 | +0.1378 |
| dof16 | white_object | moment | ours | 4 | 1 | +0.1466 | 0.2404 | 12.38 | +0.1384 |
| dof16 | white_object | moment | ours | 16 | 1 | +0.1465 | 0.2309 | 12.73 | +0.1382 |
| dof16 | white_object | moment | ours | 64 | 1 | +0.1465 | 0.2285 | 12.82 | +0.1383 |
| dof16 | white_object | r1 | ours | 1 | 1 | -0.0001 | 0.1942 | 14.24 | +0.0000 |
| dof16 | white_object | r1 | ours | 4 | 1 | -0.0174 | 0.0921 | 20.72 | -0.0174 |
| dof16 | white_object | r1 | ours | 16 | 1 | -0.0009 | 0.0509 | 25.87 | -0.0018 |
| dof16 | white_object | r1 | ours | 64 | 1 | -0.0072 | 0.0243 | 32.28 | -0.0075 |
| dof16 | white_object | r2 | ours | 1 | 1 | -0.0227 | 0.1357 | 17.35 | -0.0225 |
| dof16 | white_object | r2 | ours | 4 | 1 | -0.0065 | 0.0663 | 23.57 | -0.0068 |
| dof16 | white_object | r2 | ours | 16 | 1 | -0.0091 | 0.0357 | 28.94 | -0.0093 |
| dof16 | white_object | r2 | ours | 64 | 1 | -0.0076 | 0.0199 | 34.01 | -0.0078 |
| dof16 | white_object | r4 | ours | 1 | 1 | -0.0113 | 0.1452 | 16.76 | -0.0113 |
| dof16 | white_object | r4 | ours | 4 | 1 | -0.0056 | 0.0752 | 22.48 | -0.0060 |
| dof16 | white_object | r4 | ours | 16 | 1 | -0.0062 | 0.0385 | 28.29 | -0.0066 |
| dof16 | white_object | r4 | ours | 64 | 1 | -0.0082 | 0.0199 | 34.01 | -0.0085 |
| dof4 | backrest | moment | ours | 1 | 1 | -0.0016 | 0.1388 | 17.15 | -0.0046 |
| dof4 | backrest | moment | ours | 4 | 1 | -0.0012 | 0.1042 | 19.64 | -0.0042 |
| dof4 | backrest | moment | ours | 16 | 1 | -0.0012 | 0.0936 | 20.58 | -0.0042 |
| dof4 | backrest | moment | ours | 64 | 1 | -0.0012 | 0.0907 | 20.85 | -0.0042 |
| dof4 | backrest | r1 | ours | 1 | 1 | -0.0063 | 0.1610 | 15.86 | -0.0070 |
| dof4 | backrest | r1 | ours | 4 | 1 | -0.0051 | 0.0771 | 22.26 | -0.0050 |
| dof4 | backrest | r1 | ours | 16 | 1 | -0.0042 | 0.0428 | 27.37 | -0.0043 |
| dof4 | backrest | r1 | ours | 64 | 1 | -0.0049 | 0.0197 | 34.10 | -0.0050 |
| dof4 | backrest | r2 | ours | 1 | 1 | -0.0052 | 0.1075 | 19.37 | -0.0052 |
| dof4 | backrest | r2 | ours | 4 | 1 | -0.0047 | 0.0534 | 25.45 | -0.0048 |
| dof4 | backrest | r2 | ours | 16 | 1 | -0.0047 | 0.0285 | 30.91 | -0.0048 |
| dof4 | backrest | r2 | ours | 64 | 1 | -0.0049 | 0.0153 | 36.32 | -0.0050 |
| dof4 | backrest | r4 | ours | 1 | 1 | -0.0050 | 0.1182 | 18.55 | -0.0052 |
| dof4 | backrest | r4 | ours | 4 | 1 | -0.0048 | 0.0705 | 23.04 | -0.0048 |
| dof4 | backrest | r4 | ours | 16 | 1 | -0.0048 | 0.0354 | 29.01 | -0.0049 |
| dof4 | backrest | r4 | ours | 64 | 1 | -0.0048 | 0.0178 | 34.99 | -0.0049 |
| dof4 | bike_frame | moment | ours | 1 | 1 | +0.0061 | 0.1235 | 18.17 | +0.0058 |
| dof4 | bike_frame | moment | ours | 4 | 1 | +0.0063 | 0.0671 | 23.47 | +0.0060 |
| dof4 | bike_frame | moment | ours | 16 | 1 | +0.0062 | 0.0421 | 27.51 | +0.0060 |
| dof4 | bike_frame | moment | ours | 64 | 1 | +0.0063 | 0.0330 | 29.62 | +0.0061 |
| dof4 | bike_frame | r1 | ours | 1 | 1 | -0.0027 | 0.1290 | 17.79 | -0.0029 |
| dof4 | bike_frame | r1 | ours | 4 | 1 | -0.0028 | 0.0622 | 24.12 | -0.0030 |
| dof4 | bike_frame | r1 | ours | 16 | 1 | -0.0027 | 0.0326 | 29.75 | -0.0029 |
| dof4 | bike_frame | r1 | ours | 64 | 1 | -0.0025 | 0.0171 | 35.32 | -0.0027 |
| dof4 | bike_frame | r2 | ours | 1 | 1 | -0.0036 | 0.1255 | 18.02 | -0.0039 |
| dof4 | bike_frame | r2 | ours | 4 | 1 | -0.0028 | 0.0631 | 24.00 | -0.0030 |
| dof4 | bike_frame | r2 | ours | 16 | 1 | -0.0026 | 0.0317 | 29.99 | -0.0028 |
| dof4 | bike_frame | r2 | ours | 64 | 1 | -0.0025 | 0.0158 | 36.04 | -0.0027 |
| dof4 | bike_frame | r4 | ours | 1 | 1 | -0.0024 | 0.1263 | 17.97 | -0.0026 |
| dof4 | bike_frame | r4 | ours | 4 | 1 | -0.0025 | 0.0631 | 24.00 | -0.0027 |
| dof4 | bike_frame | r4 | ours | 16 | 1 | -0.0026 | 0.0317 | 29.98 | -0.0028 |
| dof4 | bike_frame | r4 | ours | 64 | 1 | -0.0026 | 0.0168 | 35.51 | -0.0028 |
| dof4 | white_object | moment | ours | 1 | 1 | +0.0544 | 0.1918 | 14.34 | +0.0515 |
| dof4 | white_object | moment | ours | 4 | 1 | +0.0554 | 0.1599 | 15.92 | +0.0526 |
| dof4 | white_object | moment | ours | 16 | 1 | +0.0559 | 0.1503 | 16.46 | +0.0531 |
| dof4 | white_object | moment | ours | 64 | 1 | +0.0560 | 0.1479 | 16.60 | +0.0531 |
| dof4 | white_object | r1 | ours | 1 | 1 | -0.0066 | 0.1726 | 15.26 | -0.0072 |
| dof4 | white_object | r1 | ours | 4 | 1 | -0.0086 | 0.0854 | 21.37 | -0.0088 |
| dof4 | white_object | r1 | ours | 16 | 1 | -0.0073 | 0.0430 | 27.33 | -0.0075 |
| dof4 | white_object | r1 | ours | 64 | 1 | -0.0073 | 0.0197 | 34.10 | -0.0076 |
| dof4 | white_object | r2 | ours | 1 | 1 | -0.0086 | 0.1209 | 18.35 | -0.0089 |
| dof4 | white_object | r2 | ours | 4 | 1 | -0.0077 | 0.0620 | 24.16 | -0.0079 |
| dof4 | white_object | r2 | ours | 16 | 1 | -0.0076 | 0.0336 | 29.48 | -0.0078 |
| dof4 | white_object | r2 | ours | 64 | 1 | -0.0074 | 0.0179 | 34.94 | -0.0076 |
| dof4 | white_object | r4 | ours | 1 | 1 | -0.0073 | 0.1335 | 17.49 | -0.0075 |
| dof4 | white_object | r4 | ours | 4 | 1 | -0.0078 | 0.0775 | 22.21 | -0.0081 |
| dof4 | white_object | r4 | ours | 16 | 1 | -0.0078 | 0.0403 | 27.89 | -0.0080 |
| dof4 | white_object | r4 | ours | 64 | 1 | -0.0074 | 0.0207 | 33.68 | -0.0077 |
| dof8 | backrest | moment | ours | 1 | 1 | +0.0058 | 0.1555 | 16.17 | +0.0021 |
| dof8 | backrest | moment | ours | 4 | 1 | +0.0060 | 0.1216 | 18.30 | +0.0022 |
| dof8 | backrest | moment | ours | 16 | 1 | +0.0059 | 0.1113 | 19.07 | +0.0022 |
| dof8 | backrest | moment | ours | 64 | 1 | +0.0059 | 0.1086 | 19.29 | +0.0022 |
| dof8 | backrest | r1 | ours | 1 | 1 | -0.0069 | 0.1660 | 15.60 | -0.0064 |
| dof8 | backrest | r1 | ours | 4 | 1 | -0.0043 | 0.0935 | 20.58 | -0.0044 |
| dof8 | backrest | r1 | ours | 16 | 1 | -0.0049 | 0.0417 | 27.61 | -0.0051 |
| dof8 | backrest | r1 | ours | 64 | 1 | -0.0047 | 0.0235 | 32.59 | -0.0047 |
| dof8 | backrest | r2 | ours | 1 | 1 | -0.0058 | 0.1139 | 18.87 | -0.0060 |
| dof8 | backrest | r2 | ours | 4 | 1 | -0.0050 | 0.0634 | 23.96 | -0.0051 |
| dof8 | backrest | r2 | ours | 16 | 1 | -0.0047 | 0.0292 | 30.71 | -0.0048 |
| dof8 | backrest | r2 | ours | 64 | 1 | -0.0047 | 0.0162 | 35.81 | -0.0047 |
| dof8 | backrest | r4 | ours | 1 | 1 | -0.0050 | 0.1211 | 18.34 | -0.0053 |
| dof8 | backrest | r4 | ours | 4 | 1 | -0.0048 | 0.0639 | 23.89 | -0.0049 |
| dof8 | backrest | r4 | ours | 16 | 1 | -0.0048 | 0.0312 | 30.12 | -0.0049 |
| dof8 | backrest | r4 | ours | 64 | 1 | -0.0048 | 0.0163 | 35.75 | -0.0049 |
| dof8 | bike_frame | moment | ours | 1 | 1 | +0.0184 | 0.1383 | 17.18 | +0.0179 |
| dof8 | bike_frame | moment | ours | 4 | 1 | +0.0188 | 0.0875 | 21.16 | +0.0184 |
| dof8 | bike_frame | moment | ours | 16 | 1 | +0.0189 | 0.0688 | 23.24 | +0.0185 |
| dof8 | bike_frame | moment | ours | 64 | 1 | +0.0189 | 0.0634 | 23.96 | +0.0185 |
| dof8 | bike_frame | r1 | ours | 1 | 1 | -0.0010 | 0.1729 | 15.24 | -0.0010 |
| dof8 | bike_frame | r1 | ours | 4 | 1 | -0.0024 | 0.0830 | 21.62 | -0.0026 |
| dof8 | bike_frame | r1 | ours | 16 | 1 | -0.0020 | 0.0452 | 26.89 | -0.0021 |
| dof8 | bike_frame | r1 | ours | 64 | 1 | -0.0024 | 0.0225 | 32.96 | -0.0025 |
| dof8 | bike_frame | r2 | ours | 1 | 1 | -0.0034 | 0.1256 | 18.02 | -0.0037 |
| dof8 | bike_frame | r2 | ours | 4 | 1 | -0.0026 | 0.0648 | 23.77 | -0.0028 |
| dof8 | bike_frame | r2 | ours | 16 | 1 | -0.0024 | 0.0327 | 29.70 | -0.0026 |
| dof8 | bike_frame | r2 | ours | 64 | 1 | -0.0026 | 0.0162 | 35.82 | -0.0028 |
| dof8 | bike_frame | r4 | ours | 1 | 1 | -0.0031 | 0.1298 | 17.73 | -0.0033 |
| dof8 | bike_frame | r4 | ours | 4 | 1 | -0.0027 | 0.0637 | 23.91 | -0.0028 |
| dof8 | bike_frame | r4 | ours | 16 | 1 | -0.0024 | 0.0345 | 29.25 | -0.0025 |
| dof8 | bike_frame | r4 | ours | 64 | 1 | -0.0025 | 0.0181 | 34.85 | -0.0027 |
| dof8 | white_object | moment | ours | 1 | 1 | +0.0978 | 0.2357 | 12.55 | +0.0925 |
| dof8 | white_object | moment | ours | 4 | 1 | +0.0992 | 0.2063 | 13.71 | +0.0939 |
| dof8 | white_object | moment | ours | 16 | 1 | +0.0992 | 0.1975 | 14.09 | +0.0939 |
| dof8 | white_object | moment | ours | 64 | 1 | +0.0991 | 0.1951 | 14.19 | +0.0938 |
| dof8 | white_object | r1 | ours | 1 | 1 | -0.0154 | 0.1852 | 14.65 | -0.0153 |
| dof8 | white_object | r1 | ours | 4 | 1 | -0.0034 | 0.0973 | 20.23 | -0.0038 |
| dof8 | white_object | r1 | ours | 16 | 1 | -0.0066 | 0.0445 | 27.03 | -0.0069 |
| dof8 | white_object | r1 | ours | 64 | 1 | -0.0085 | 0.0282 | 30.99 | -0.0088 |
| dof8 | white_object | r2 | ours | 1 | 1 | -0.0053 | 0.1290 | 17.79 | -0.0057 |
| dof8 | white_object | r2 | ours | 4 | 1 | -0.0035 | 0.0688 | 23.25 | -0.0039 |
| dof8 | white_object | r2 | ours | 16 | 1 | -0.0083 | 0.0335 | 29.51 | -0.0086 |
| dof8 | white_object | r2 | ours | 64 | 1 | -0.0088 | 0.0195 | 34.19 | -0.0090 |
| dof8 | white_object | r4 | ours | 1 | 1 | -0.0073 | 0.1461 | 16.70 | -0.0077 |
| dof8 | white_object | r4 | ours | 4 | 1 | -0.0084 | 0.0731 | 22.72 | -0.0086 |
| dof8 | white_object | r4 | ours | 16 | 1 | -0.0071 | 0.0373 | 28.57 | -0.0074 |
| dof8 | white_object | r4 | ours | 64 | 1 | -0.0073 | 0.0200 | 33.98 | -0.0076 |
| mbcam16 | backrest | moment | ours | 1 | 1 | +0.0068 | 0.1328 | 17.53 | +0.0058 |
| mbcam16 | backrest | moment | ours | 4 | 1 | +0.0069 | 0.0983 | 20.15 | +0.0060 |
| mbcam16 | backrest | moment | ours | 16 | 1 | +0.0068 | 0.0871 | 21.20 | +0.0059 |
| mbcam16 | backrest | moment | ours | 64 | 1 | +0.0069 | 0.0841 | 21.51 | +0.0059 |
| mbcam16 | backrest | r1 | ours | 1 | 1 | -0.0046 | 0.1303 | 17.70 | -0.0047 |
| mbcam16 | backrest | r1 | ours | 4 | 1 | -0.0043 | 0.0655 | 23.67 | -0.0044 |
| mbcam16 | backrest | r1 | ours | 16 | 1 | -0.0049 | 0.0286 | 30.88 | -0.0049 |
| mbcam16 | backrest | r1 | ours | 64 | 1 | -0.0047 | 0.0198 | 34.05 | -0.0047 |
| mbcam16 | backrest | r2 | ours | 1 | 1 | -0.0047 | 0.0973 | 20.24 | -0.0047 |
| mbcam16 | backrest | r2 | ours | 4 | 1 | -0.0049 | 0.0489 | 26.21 | -0.0049 |
| mbcam16 | backrest | r2 | ours | 16 | 1 | -0.0048 | 0.0250 | 32.03 | -0.0048 |
| mbcam16 | backrest | r2 | ours | 64 | 1 | -0.0048 | 0.0140 | 37.10 | -0.0049 |
| mbcam16 | backrest | r4 | ours | 1 | 1 | -0.0050 | 0.1040 | 19.66 | -0.0051 |
| mbcam16 | backrest | r4 | ours | 4 | 1 | -0.0047 | 0.0496 | 26.09 | -0.0048 |
| mbcam16 | backrest | r4 | ours | 16 | 1 | -0.0047 | 0.0258 | 31.77 | -0.0048 |
| mbcam16 | backrest | r4 | ours | 64 | 1 | -0.0048 | 0.0156 | 36.15 | -0.0049 |
| mbcam16 | bike_frame | moment | ours | 1 | 1 | +0.0471 | 0.1790 | 14.94 | +0.0466 |
| mbcam16 | bike_frame | moment | ours | 4 | 1 | +0.0468 | 0.1420 | 16.95 | +0.0463 |
| mbcam16 | bike_frame | moment | ours | 16 | 1 | +0.0469 | 0.1312 | 17.64 | +0.0465 |
| mbcam16 | bike_frame | moment | ours | 64 | 1 | +0.0469 | 0.1282 | 17.84 | +0.0465 |
| mbcam16 | bike_frame | r1 | ours | 1 | 1 | -0.0025 | 0.1955 | 14.18 | -0.0027 |
| mbcam16 | bike_frame | r1 | ours | 4 | 1 | -0.0029 | 0.0664 | 23.55 | -0.0031 |
| mbcam16 | bike_frame | r1 | ours | 16 | 1 | -0.0028 | 0.0329 | 29.67 | -0.0030 |
| mbcam16 | bike_frame | r1 | ours | 64 | 1 | -0.0028 | 0.0177 | 35.03 | -0.0030 |
| mbcam16 | bike_frame | r2 | ours | 1 | 1 | -0.0029 | 0.1253 | 18.04 | -0.0031 |
| mbcam16 | bike_frame | r2 | ours | 4 | 1 | -0.0027 | 0.0597 | 24.47 | -0.0028 |
| mbcam16 | bike_frame | r2 | ours | 16 | 1 | -0.0027 | 0.0311 | 30.14 | -0.0029 |
| mbcam16 | bike_frame | r2 | ours | 64 | 1 | -0.0028 | 0.0162 | 35.80 | -0.0030 |
| mbcam16 | bike_frame | r4 | ours | 1 | 1 | -0.0029 | 0.1235 | 18.17 | -0.0032 |
| mbcam16 | bike_frame | r4 | ours | 4 | 1 | -0.0026 | 0.0626 | 24.07 | -0.0028 |
| mbcam16 | bike_frame | r4 | ours | 16 | 1 | -0.0027 | 0.0346 | 29.22 | -0.0029 |
| mbcam16 | bike_frame | r4 | ours | 64 | 1 | -0.0028 | 0.0182 | 34.81 | -0.0030 |
| mbcam16 | white_object | moment | ours | 1 | 1 | +0.0235 | 0.1484 | 16.57 | +0.0220 |
| mbcam16 | white_object | moment | ours | 4 | 1 | +0.0241 | 0.1073 | 19.39 | +0.0227 |
| mbcam16 | white_object | moment | ours | 16 | 1 | +0.0244 | 0.0939 | 20.54 | +0.0229 |
| mbcam16 | white_object | moment | ours | 64 | 1 | +0.0244 | 0.0901 | 20.90 | +0.0229 |
| mbcam16 | white_object | r1 | ours | 1 | 1 | -0.0023 | 0.1497 | 16.49 | -0.0026 |
| mbcam16 | white_object | r1 | ours | 4 | 1 | -0.0044 | 0.0745 | 22.55 | -0.0047 |
| mbcam16 | white_object | r1 | ours | 16 | 1 | -0.0078 | 0.0333 | 29.56 | -0.0081 |
| mbcam16 | white_object | r1 | ours | 64 | 1 | -0.0064 | 0.0221 | 33.10 | -0.0067 |
| mbcam16 | white_object | r2 | ours | 1 | 1 | -0.0070 | 0.1131 | 18.93 | -0.0073 |
| mbcam16 | white_object | r2 | ours | 4 | 1 | -0.0074 | 0.0578 | 24.76 | -0.0077 |
| mbcam16 | white_object | r2 | ours | 16 | 1 | -0.0072 | 0.0292 | 30.69 | -0.0075 |
| mbcam16 | white_object | r2 | ours | 64 | 1 | -0.0075 | 0.0164 | 35.70 | -0.0078 |
| mbcam16 | white_object | r4 | ours | 1 | 1 | -0.0084 | 0.1207 | 18.37 | -0.0088 |
| mbcam16 | white_object | r4 | ours | 4 | 1 | -0.0073 | 0.0579 | 24.74 | -0.0075 |
| mbcam16 | white_object | r4 | ours | 16 | 1 | -0.0073 | 0.0301 | 30.43 | -0.0076 |
| mbcam16 | white_object | r4 | ours | 64 | 1 | -0.0074 | 0.0182 | 34.81 | -0.0077 |
| mbcam48 | backrest | moment | ours | 1 | 1 | +0.0203 | 0.1740 | 15.19 | +0.0184 |
| mbcam48 | backrest | moment | ours | 4 | 1 | +0.0204 | 0.1425 | 16.92 | +0.0184 |
| mbcam48 | backrest | moment | ours | 16 | 1 | +0.0202 | 0.1334 | 17.50 | +0.0183 |
| mbcam48 | backrest | moment | ours | 64 | 1 | +0.0202 | 0.1310 | 17.66 | +0.0183 |
| mbcam48 | backrest | r1 | ours | 1 | 1 | -0.0043 | 0.1499 | 16.49 | -0.0046 |
| mbcam48 | backrest | r1 | ours | 4 | 1 | -0.0046 | 0.0894 | 20.97 | -0.0049 |
| mbcam48 | backrest | r1 | ours | 16 | 1 | -0.0056 | 0.0371 | 28.62 | -0.0056 |
| mbcam48 | backrest | r1 | ours | 64 | 1 | -0.0054 | 0.0200 | 33.97 | -0.0054 |
| mbcam48 | backrest | r2 | ours | 1 | 1 | -0.0050 | 0.1026 | 19.78 | -0.0051 |
| mbcam48 | backrest | r2 | ours | 4 | 1 | -0.0050 | 0.0529 | 25.52 | -0.0051 |
| mbcam48 | backrest | r2 | ours | 16 | 1 | -0.0053 | 0.0265 | 31.54 | -0.0053 |
| mbcam48 | backrest | r2 | ours | 64 | 1 | -0.0053 | 0.0151 | 36.43 | -0.0053 |
| mbcam48 | backrest | r4 | ours | 1 | 1 | -0.0052 | 0.1049 | 19.59 | -0.0053 |
| mbcam48 | backrest | r4 | ours | 4 | 1 | -0.0052 | 0.0572 | 24.85 | -0.0052 |
| mbcam48 | backrest | r4 | ours | 16 | 1 | -0.0052 | 0.0276 | 31.17 | -0.0053 |
| mbcam48 | backrest | r4 | ours | 64 | 1 | -0.0052 | 0.0158 | 36.03 | -0.0053 |
| mbcam48 | bike_frame | moment | ours | 1 | 1 | +0.1163 | 0.2673 | 11.46 | +0.1152 |
| mbcam48 | bike_frame | moment | ours | 4 | 1 | +0.1173 | 0.2415 | 12.34 | +0.1163 |
| mbcam48 | bike_frame | moment | ours | 16 | 1 | +0.1173 | 0.2342 | 12.61 | +0.1164 |
| mbcam48 | bike_frame | moment | ours | 64 | 1 | +0.1174 | 0.2324 | 12.67 | +0.1164 |
| mbcam48 | bike_frame | r1 | ours | 1 | 1 | -0.0045 | 0.2157 | 13.32 | -0.0049 |
| mbcam48 | bike_frame | r1 | ours | 4 | 1 | -0.0012 | 0.1387 | 17.16 | -0.0014 |
| mbcam48 | bike_frame | r1 | ours | 16 | 1 | -0.0034 | 0.0659 | 23.62 | -0.0036 |
| mbcam48 | bike_frame | r1 | ours | 64 | 1 | -0.0027 | 0.0326 | 29.74 | -0.0029 |
| mbcam48 | bike_frame | r2 | ours | 1 | 1 | -0.0022 | 0.1298 | 17.73 | -0.0025 |
| mbcam48 | bike_frame | r2 | ours | 4 | 1 | -0.0024 | 0.0649 | 23.76 | -0.0026 |
| mbcam48 | bike_frame | r2 | ours | 16 | 1 | -0.0026 | 0.0349 | 29.15 | -0.0028 |
| mbcam48 | bike_frame | r2 | ours | 64 | 1 | -0.0026 | 0.0191 | 34.36 | -0.0028 |
| mbcam48 | bike_frame | r4 | ours | 1 | 1 | -0.0031 | 0.1389 | 17.15 | -0.0034 |
| mbcam48 | bike_frame | r4 | ours | 4 | 1 | -0.0025 | 0.0680 | 23.35 | -0.0027 |
| mbcam48 | bike_frame | r4 | ours | 16 | 1 | -0.0027 | 0.0375 | 28.52 | -0.0029 |
| mbcam48 | bike_frame | r4 | ours | 64 | 1 | -0.0026 | 0.0182 | 34.78 | -0.0028 |
| mbcam48 | white_object | moment | ours | 1 | 1 | +0.0668 | 0.1908 | 14.39 | +0.0639 |
| mbcam48 | white_object | moment | ours | 4 | 1 | +0.0670 | 0.1563 | 16.12 | +0.0641 |
| mbcam48 | white_object | moment | ours | 16 | 1 | +0.0671 | 0.1461 | 16.71 | +0.0642 |
| mbcam48 | white_object | moment | ours | 64 | 1 | +0.0671 | 0.1434 | 16.87 | +0.0642 |
| mbcam48 | white_object | r1 | ours | 1 | 1 | +0.0055 | 0.1678 | 15.51 | +0.0048 |
| mbcam48 | white_object | r1 | ours | 4 | 1 | +0.0022 | 0.0955 | 20.40 | +0.0015 |
| mbcam48 | white_object | r1 | ours | 16 | 1 | -0.0119 | 0.0418 | 27.57 | -0.0124 |
| mbcam48 | white_object | r1 | ours | 64 | 1 | -0.0088 | 0.0217 | 33.27 | -0.0093 |
| mbcam48 | white_object | r2 | ours | 1 | 1 | -0.0053 | 0.1158 | 18.72 | -0.0058 |
| mbcam48 | white_object | r2 | ours | 4 | 1 | -0.0082 | 0.0595 | 24.51 | -0.0087 |
| mbcam48 | white_object | r2 | ours | 16 | 1 | -0.0080 | 0.0296 | 30.57 | -0.0086 |
| mbcam48 | white_object | r2 | ours | 64 | 1 | -0.0082 | 0.0166 | 35.58 | -0.0087 |
| mbcam48 | white_object | r4 | ours | 1 | 1 | -0.0081 | 0.1178 | 18.57 | -0.0086 |
| mbcam48 | white_object | r4 | ours | 4 | 1 | -0.0087 | 0.0633 | 23.97 | -0.0092 |
| mbcam48 | white_object | r4 | ours | 16 | 1 | -0.0082 | 0.0305 | 30.32 | -0.0087 |
| mbcam48 | white_object | r4 | ours | 64 | 1 | -0.0083 | 0.0173 | 35.22 | -0.0089 |
| mbobj32 | backrest | moment | ours | 1 | 1 | -0.0053 | 0.0934 | 20.60 | -0.0054 |
| mbobj32 | backrest | moment | ours | 4 | 1 | -0.0048 | 0.0478 | 26.42 | -0.0049 |
| mbobj32 | backrest | moment | ours | 16 | 1 | -0.0047 | 0.0250 | 32.04 | -0.0048 |
| mbobj32 | backrest | moment | ours | 64 | 1 | -0.0047 | 0.0145 | 36.75 | -0.0048 |
| mbobj32 | backrest | r1 | ours | 1 | 1 | -0.0052 | 0.0936 | 20.57 | -0.0052 |
| mbobj32 | backrest | r1 | ours | 4 | 1 | -0.0049 | 0.0475 | 26.47 | -0.0050 |
| mbobj32 | backrest | r1 | ours | 16 | 1 | -0.0047 | 0.0250 | 32.05 | -0.0048 |
| mbobj32 | backrest | r1 | ours | 64 | 1 | -0.0047 | 0.0145 | 36.75 | -0.0048 |
| mbobj32 | backrest | r2 | ours | 1 | 1 | -0.0054 | 0.0933 | 20.60 | -0.0055 |
| mbobj32 | backrest | r2 | ours | 4 | 1 | -0.0049 | 0.0476 | 26.44 | -0.0050 |
| mbobj32 | backrest | r2 | ours | 16 | 1 | -0.0048 | 0.0250 | 32.05 | -0.0048 |
| mbobj32 | backrest | r2 | ours | 64 | 1 | -0.0048 | 0.0145 | 36.75 | -0.0048 |
| mbobj32 | backrest | r4 | ours | 1 | 1 | -0.0053 | 0.0934 | 20.59 | -0.0054 |
| mbobj32 | backrest | r4 | ours | 4 | 1 | -0.0050 | 0.0476 | 26.45 | -0.0051 |
| mbobj32 | backrest | r4 | ours | 16 | 1 | -0.0048 | 0.0250 | 32.05 | -0.0049 |
| mbobj32 | backrest | r4 | ours | 64 | 1 | -0.0047 | 0.0145 | 36.75 | -0.0048 |
| mbobj32 | bike_frame | moment | ours | 1 | 1 | -0.0039 | 0.1168 | 18.65 | -0.0041 |
| mbobj32 | bike_frame | moment | ours | 4 | 1 | -0.0032 | 0.0604 | 24.38 | -0.0034 |
| mbobj32 | bike_frame | moment | ours | 16 | 1 | -0.0031 | 0.0332 | 29.57 | -0.0033 |
| mbobj32 | bike_frame | moment | ours | 64 | 1 | -0.0031 | 0.0215 | 33.34 | -0.0033 |
| mbobj32 | bike_frame | r1 | ours | 1 | 1 | -0.0030 | 0.1163 | 18.69 | -0.0032 |
| mbobj32 | bike_frame | r1 | ours | 4 | 1 | -0.0024 | 0.0597 | 24.48 | -0.0026 |
| mbobj32 | bike_frame | r1 | ours | 16 | 1 | -0.0025 | 0.0316 | 30.00 | -0.0026 |
| mbobj32 | bike_frame | r1 | ours | 64 | 1 | -0.0026 | 0.0192 | 34.35 | -0.0028 |
| mbobj32 | bike_frame | r2 | ours | 1 | 1 | -0.0029 | 0.1161 | 18.70 | -0.0031 |
| mbobj32 | bike_frame | r2 | ours | 4 | 1 | -0.0028 | 0.0591 | 24.56 | -0.0030 |
| mbobj32 | bike_frame | r2 | ours | 16 | 1 | -0.0026 | 0.0314 | 30.05 | -0.0028 |
| mbobj32 | bike_frame | r2 | ours | 64 | 1 | -0.0026 | 0.0190 | 34.44 | -0.0027 |
| mbobj32 | bike_frame | r4 | ours | 1 | 1 | -0.0030 | 0.1162 | 18.70 | -0.0032 |
| mbobj32 | bike_frame | r4 | ours | 4 | 1 | -0.0028 | 0.0595 | 24.51 | -0.0030 |
| mbobj32 | bike_frame | r4 | ours | 16 | 1 | -0.0026 | 0.0315 | 30.03 | -0.0027 |
| mbobj32 | bike_frame | r4 | ours | 64 | 1 | -0.0026 | 0.0190 | 34.44 | -0.0028 |
| mbobj32 | white_object | moment | ours | 1 | 1 | -0.0081 | 0.1111 | 19.09 | -0.0084 |
| mbobj32 | white_object | moment | ours | 4 | 1 | -0.0076 | 0.0571 | 24.86 | -0.0079 |
| mbobj32 | white_object | moment | ours | 16 | 1 | -0.0075 | 0.0299 | 30.49 | -0.0078 |
| mbobj32 | white_object | moment | ours | 64 | 1 | -0.0075 | 0.0173 | 35.22 | -0.0077 |
| mbobj32 | white_object | r1 | ours | 1 | 1 | -0.0085 | 0.1116 | 19.05 | -0.0088 |
| mbobj32 | white_object | r1 | ours | 4 | 1 | -0.0077 | 0.0567 | 24.93 | -0.0080 |
| mbobj32 | white_object | r1 | ours | 16 | 1 | -0.0074 | 0.0299 | 30.50 | -0.0077 |
| mbobj32 | white_object | r1 | ours | 64 | 1 | -0.0074 | 0.0173 | 35.23 | -0.0077 |
| mbobj32 | white_object | r2 | ours | 1 | 1 | -0.0087 | 0.1116 | 19.05 | -0.0090 |
| mbobj32 | white_object | r2 | ours | 4 | 1 | -0.0076 | 0.0570 | 24.89 | -0.0078 |
| mbobj32 | white_object | r2 | ours | 16 | 1 | -0.0074 | 0.0299 | 30.48 | -0.0077 |
| mbobj32 | white_object | r2 | ours | 64 | 1 | -0.0074 | 0.0173 | 35.23 | -0.0076 |
| mbobj32 | white_object | r4 | ours | 1 | 1 | -0.0088 | 0.1108 | 19.11 | -0.0091 |
| mbobj32 | white_object | r4 | ours | 4 | 1 | -0.0078 | 0.0571 | 24.87 | -0.0080 |
| mbobj32 | white_object | r4 | ours | 16 | 1 | -0.0075 | 0.0299 | 30.49 | -0.0078 |
| mbobj32 | white_object | r4 | ours | 64 | 1 | -0.0073 | 0.0174 | 35.19 | -0.0076 |
| pinhole | backrest | default | ours | 1 | 1 | -0.0052 | 0.0934 | 20.60 | -0.0053 |
| pinhole | backrest | default | ours | 4 | 1 | -0.0050 | 0.0477 | 26.43 | -0.0050 |
| pinhole | backrest | default | ours | 16 | 1 | -0.0048 | 0.0250 | 32.05 | -0.0049 |
| pinhole | backrest | default | ours | 64 | 1 | -0.0047 | 0.0145 | 36.77 | -0.0048 |
| pinhole | bike_frame | default | ours | 1 | 1 | -0.0028 | 0.1161 | 18.70 | -0.0030 |
| pinhole | bike_frame | default | ours | 4 | 1 | -0.0026 | 0.0593 | 24.54 | -0.0028 |
| pinhole | bike_frame | default | ours | 16 | 1 | -0.0025 | 0.0315 | 30.05 | -0.0027 |
| pinhole | bike_frame | default | ours | 64 | 1 | -0.0026 | 0.0190 | 34.42 | -0.0028 |
| pinhole | white_object | default | ours | 1 | 1 | -0.0084 | 0.1112 | 19.07 | -0.0087 |
| pinhole | white_object | default | ours | 4 | 1 | -0.0078 | 0.0570 | 24.89 | -0.0081 |
| pinhole | white_object | default | ours | 16 | 1 | -0.0075 | 0.0298 | 30.52 | -0.0077 |
| pinhole | white_object | default | ours | 64 | 1 | -0.0074 | 0.0173 | 35.25 | -0.0077 |
