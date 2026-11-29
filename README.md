# FilmBench

FilmBench examines original photographs of thin coating coupons. It reads a marked source trace, a fixed intact-film witness, and the measured support of the local window. A separate edge ledger reads signed adjacent source values at actual coating boundaries. The aligned repeat tools open real saved windows or edge coordinates. [A Department of Energy research report illustrates use of transmission images to observe thin-film optical defects.](https://digital.library.unt.edu/ark%3A/67531/metadc711756/m2/1/high_res_d/6700.pdf)

Run `docker compose up --build -d` here and visit `http://127.0.0.1:8229`. Open **Coating coupon K-7**. In **Coating mark ledger**, mark the trace and a separate intact-film point, then **Save finding**. On an aligned reflected or transmitted capture, select the actual saved window in **Coating mark repeat**. **Coating edge ledger** and **Coating edge repeat** provide independent saved edge readings.

## Thin-film trim resistor cards

**Open trim resistor card** builds a synthetic resistor-card survey with a material photograph, a correct finished-part repeat and a faulty repeat. The trim card JSON (pads, segments with each neck and permission coordinate, the two factory marks, external pad-pair reading windows and the two film-face witnesses) loads from the exercise button under **Coating trim order ledger**.

The ledger reads every neck at its original coordinate: dark film means the neck still conducts, bright substrate means the segment is already open and can never be restored, and a neck may only be cut when its neighbouring permission spot shows a dark imprint. Legal cut combinations are solved as resistor networks (all other external pins float) and must satisfy every reading window at once. Factory marks stay intact only while every crossed neck remains conducting; when the two marks cannot both be kept, the two actual single-mark openings, their computed end-to-end ohms and the marks each preserve are offered for a **Save finding** choice. If no legal plan meets the readings the tool states that this card revision cannot produce the part. A new material drawing is simply a new card JSON: open the order, save it and reopen it later.

In **Coating trim order repeat**, select the saved order on the aligned finished-part photograph. Each neck is rechecked at its original coordinate and wrong cuts, missing photograph windows and indeterminate tones are reported separately; the two film-face witness readings travel with the order and are re-checked. The finding can only be **Verify**-ed when every ordered neck matches and all witnesses are photographed.

K-7 and the trim card are generated. The tool reports image-level original light and coverage, with recorded image spacing for apparent area. Upload PNG, TIFF, JPEG or WebP images at up to 1024 pixels on a side and 750,000 pixels total. A separate monochrome original support image is optional. Reflected and transmitted exposures are recorded in the capture metadata.

The generic viewer, native masks, marks, photometry, review and exchange share code with PhotoStrip. Film windows, original edge comparisons, their two repeat tools and the K-7 demo are native to FilmBench.
