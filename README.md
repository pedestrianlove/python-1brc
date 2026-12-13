# 1brc in pyhon

## 0. Baseline
- 8m58s
```bash
537.07user 1.51system 8:58.61elapsed 99%CPU (0avgtext+0avgdata 10240maxresident)k
0inputs+0outputs (0major+1134minor)pagefaults 0swaps
```

## 1. Asyncio
- 8m0s
```bash
1,000,000,000 measurements, 413 stations from 13796.0 MB in 480.79s (28.7 MB/s)
468.63user 13.74system 8:00.83elapsed 100%CPU (0avgtext+0avgdata 110384maxresident)k
0inputs+0outputs (0major+12440928minor)pagefaults 0swaps
```

## 2. Polars CPU
- 6s
```bash
144.11user 27.34system 0:06.88elapsed 2489%CPU (0avgtext+0avgdata 3792244maxresident)k
0inputs+0outputs (0major+2007759minor)pagefaults 0swaps
```

## 3. Polars GPU
- TBD
