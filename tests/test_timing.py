import csv
import tempfile
import unittest
from pathlib import Path

from gsprof.timing import REFERENCE_STAGES, classify_kernel, reference_timings, kernel_timings


def write(path, rows):
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


class TimingTests(unittest.TestCase):
    def samples(self):
        # Anti-correlated operations: median(a+b)=10, median(a)+median(b)=0.
        return [dict(run_id='r', view_id=0, repeat=i, preprocess_ms=1,
                     pair_scan_ms=a, pair_materialize_ms=b, sort_ms=2,
                     range_ms=1, raster_ms=3, stage_sum_ms=7+a+b, e2e_gpu_ms=99)
                for i, (a,b) in enumerate([(0,10), (10,0), (0,0)])]

    def test_sum_before_median_and_independent_forward(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'raw.csv';write(p,self.samples())
            r=reference_timings(p)[('r',0)]
            self.assertEqual(r['projection_ms'],1)
            self.assertEqual(r['sorting_ms'],13)
            self.assertEqual(r['sort_kernel_ms'],2)
            self.assertEqual(r['blending_ms'],3)
            self.assertEqual(r['e2e_ms'],99)
            self.assertEqual(r['sorting_p95_ms'],13)

    def test_invalid_repeats_and_partition_fail(self):
        cases=[]
        rows=self.samples();cases.append(rows+[rows[0]])
        rows=self.samples();cases.append([rows[0],rows[2]])
        rows=self.samples();rows[0]['stage_sum_ms']=100;cases.append(rows)
        rows=self.samples();rows[0]['sort_ms']=float('nan');cases.append(rows)
        for rows in cases:
            with self.subTest(rows=rows), tempfile.TemporaryDirectory() as d:
                p=Path(d)/'raw.csv';write(p,rows)
                with self.assertRaises(ValueError): reference_timings(p)

    def test_partition_has_each_operation_once(self):
        ops=[op for group in REFERENCE_STAGES.values() for op in group]
        self.assertEqual(len(ops),len(set(ops)))
        self.assertEqual(set(ops), {'preprocess_ms','pair_scan_ms','pair_materialize_ms',
                                   'sort_ms','range_ms','raster_ms'})

    def test_kernel_scopes_preserve_joint_and_unknown(self):
        self.assertEqual(classify_kernel('FlashGS','preprocessCUDA'),'projection_sorting_joint')
        self.assertEqual(classify_kernel('gsplat','DeviceScanKernel'),'unassigned')
        self.assertEqual(classify_kernel('Graphdeco','DeviceScanKernel'),'sorting')
        self.assertEqual(classify_kernel('Graphdeco','identifyTileRanges'),'sorting')
        self.assertEqual(classify_kernel('gsplat','intersect_tile_kernel'),'sorting')
        self.assertEqual(classify_kernel('X','helper'),'unassigned')
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'kernels.csv'
            rows=[dict(backend='FlashGS',view=0,kernel_index=i,kernel_name=name,duration_ns=1e6)
                  for i,name in enumerate(['preprocessCUDA','RadixSortKernel','identifyTileRanges','renderCUDA','helper'])]
            write(p,rows);r=kernel_timings(p)[('FlashGS',0)]
            self.assertEqual(r['ncu_kernel_sum_ms'],5)
            self.assertEqual(r['ncu_sorting_ms'],2)
            self.assertEqual(r['ncu_sort_kernel_ms'],1)
            self.assertEqual(r['ncu_projection_sorting_joint_ms'],1)
            self.assertEqual(r['ncu_unassigned_ms'],1)
            write(p,rows+[rows[0]])
            with self.assertRaises(ValueError):kernel_timings(p)


if __name__ == '__main__': unittest.main()
