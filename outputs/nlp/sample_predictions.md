# NLP sample predictions (test split: held-out machine-written sentences (grouped split))

| # | Text | Source | True | Predicted | Confidence |
|---|---|---|---|---|---|
| 1 | the leaf is a normal green color and is not wilting | paraphrase | healthy | healthy | 1.00 |
| 2 | velvety olive patches under the leaves, yellow spots on top, leaves wither | paraphrase | Leaf_Mold | Leaf_Mold | 1.00 |
| 3 | Circular, dark brown spots on the leaves with concentric rings. | plantwild_gpt | Early_blight | Early_blight | 0.99 |
| 4 | spots look wet and greasy at first then go black, worse on the leaves that get splashed | paraphrase | Bacterial_spot | Bacterial_spot | 0.96 |
| 5 | Small, dark brown spots with yellow halos on the leaves. | plantwild_gpt | Septoria_leaf_spot | Septoria_leaf_spot | 0.66 |
| 6 | the leaves have papery tan centered spots ringed with brown, very humid greenhouse | paraphrase | Target_Spot | Target_Spot | 1.00 |
| 7 | light yellow areas on older leaves, underneath a dusty olive mold growth | paraphrase | Leaf_Mold | Leaf_Mold | 0.53 |
| 8 | Small, circular, dark lesions with concentric rings on the plant's leaves. | plantwild_gpt | Early_blight | Early_blight | 1.00 |
| 9 | Dark, water-soaked lesions on the leaves, stems, and fruits of the plant. | plantwild_gpt | Late_blight | Bacterial_spot ✗ | 0.62 |
| 10 | uneven green coloring like a checkerboard on leaves, fruit has brown streaks inside | paraphrase | Tomato_mosaic_virus | Tomato_mosaic_virus | 0.45 |
