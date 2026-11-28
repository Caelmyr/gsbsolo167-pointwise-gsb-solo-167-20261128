# FilmBench

FilmBench examines original photographs of thin coating coupons. It reads a marked source trace, a fixed intact-film witness, and the measured support of the local window. A separate edge ledger reads signed adjacent source values at actual coating boundaries. The aligned repeat tools open real saved windows or edge coordinates. [A Department of Energy research report illustrates use of transmission images to observe thin-film optical defects.](https://digital.library.unt.edu/ark%3A/67531/metadc711756/m2/1/high_res_d/6700.pdf)

Run `docker compose up --build -d` here and visit `http://127.0.0.1:8229`. Open **Coating coupon K-7**. In **Coating mark ledger**, mark the trace and a separate intact-film point, then **Save finding**. On an aligned reflected or transmitted capture, select the actual saved window in **Coating mark repeat**. **Coating edge ledger** and **Coating edge repeat** provide independent saved edge readings.

K-7 is generated. The tool reports image-level original light and coverage, with recorded image spacing for apparent area. Upload PNG, TIFF, JPEG or WebP images at up to 1024 pixels on a side and 750,000 pixels total. A separate monochrome original support image is optional. Reflected and transmitted exposures are recorded in the capture metadata.

The generic viewer, native masks, marks, photometry, review and exchange share code with PhotoStrip. Film windows, original edge comparisons, their two repeat tools and the K-7 demo are native to FilmBench.
