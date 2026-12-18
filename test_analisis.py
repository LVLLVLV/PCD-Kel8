import unittest
from pathlib import Path
import csv
import json
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analisis_lengkap import (
    clean, to_db, smooth, otsu_threshold, extract_features, glcm_features,
    evaluate, METHODS, EVENT,
)


class TestPipeline(unittest.TestCase):
    def test_db_and_mask(self):
        a=np.array([[[1.,1.],[.1,1.]],[[.01,0.],[0.,1.]]])
        b=to_db(a)
        np.testing.assert_allclose(b[0],[0,-10])
        self.assertTrue(np.isnan(b[1,0]))
        self.assertAlmostEqual(b[1,1],-60.)
        self.assertTrue(np.isnan(smooth(b)[1,0]))

    def test_otsu_two_classes(self):
        v=np.r_[np.full(100,-20.),np.full(100,-4.)]
        threshold=otsu_threshold(v)
        self.assertTrue(-20.<threshold<-4.)
        self.assertEqual(int(np.sum(v<threshold)),100)

    def test_clean_small_components(self):
        m=np.zeros((12,12),dtype=bool)
        m[1:5,1:6]=True
        m[10,10]=True
        cleaned,lab,n=clean(m)
        self.assertEqual((int(cleaned.sum()),n),(20,1))
        self.assertEqual(lab[10,10],0)

    def test_geometry_and_texture(self):
        m=np.zeros((8,8),dtype=bool);m[1:5,1:6]=True
        _,lab,_=clean(m)
        row=next(extract_features(lab,np.full(m.shape,-10.),"test",METHODS[0]))
        self.assertEqual(row["jumlah_piksel"],20)
        self.assertEqual(row["luas_ha"],.2)
        self.assertEqual(row["keliling_grid_m"],180.)
        self.assertEqual(row["glcm_contrast"],0.)
        self.assertEqual(row["glcm_homogeneity"],1.)
        self.assertEqual(row["glcm_energy"],1.)

    def test_evaluation(self):
        valid=np.ones((2,2),bool)
        predictions=np.array([[1,0],[1,0]],dtype=bool)
        masks={(EVENT,m):predictions for m in METHODS}
        rows=[{"baris_y":y,"kolom_x":x,"label_proxy":v} for y,x,v in
              [(0,0,1),(0,1,1),(1,0,0),(1,1,0)]]
        out=evaluate(rows,masks,"label_proxy",valid)
        for r in out:
            self.assertEqual((r["TP"],r["TN"],r["FP"],r["FN"]),(1,1,1,1))
            self.assertAlmostEqual(r["IoU"],1/3)
            self.assertEqual(r["accuracy"],.5)

    def test_manual_requires_source(self):
        valid=np.ones((2,2),bool)
        masks={(EVENT,m):valid for m in METHODS}
        with self.assertRaises(ValueError):
            evaluate([{"baris_y":0,"kolom_x":0,"label_verifikasi":"1"}],masks,
                     "label_verifikasi",valid,reference_required=True)

    def test_real_output_consistency(self):
        root=Path(__file__).resolve().parents[1]/"hasil_analisis"
        if not root.exists():
            self.skipTest("Jalankan analisis untuk pemeriksaan integrasi")
        with (root/"ringkasan_luas.csv").open() as f:
            summary=list(csv.DictReader(f))
        with (root/"fitur_objek.csv").open() as f:
            features=list(csv.DictReader(f))
        self.assertEqual(len(summary),14)
        for row in summary:
            selected=[x for x in features if (x["scene"],x["metode"])==
                      (row["scene"],row["metode"])]
            self.assertEqual(len(selected),int(row["jumlah_objek"]))
            self.assertEqual(sum(int(x["jumlah_piksel"]) for x in selected),
                             int(row["piksel_kandidat"]))
            self.assertAlmostEqual(sum(float(x["luas_ha"]) for x in selected),
                                   float(row["luas_ha"]))
            self.assertAlmostEqual(sum(float(x["keliling_grid_m"]) for x in selected),
                                   float(row["keliling_total_grid_m"]))
        meta=json.loads((root/"metadata.json").read_text())
        with (root/"evaluasi_manual.csv").open() as f:
            manual=list(csv.DictReader(f))
        self.assertEqual(meta["n_label_manual"], int(manual[0]["n"]) if manual else 0)


if __name__=="__main__":
    unittest.main()
