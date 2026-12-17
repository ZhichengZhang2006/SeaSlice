"""Synthetic boundary tests. No generated example is written to experiment folders."""
import unittest
from scripts.gate_v18 import criteria, differences, timing, DOMAINS, FR


class GateTests(unittest.TestCase):
    def decide(self, variant="p", psnr=(.1,.1,-.05), ssim=-.0005, mse=1., niqe=-.1, speed=1.):
        rows = {ds: dict(psnr=p, ssim=ssim, mse=mse) for ds, p in zip(DOMAINS, psnr)}
        nr = dict(niqe=niqe, uranker=.1, uiqm=0, uciqe=-.1)
        return criteria(variant, rows, 100, nr, speed)["checks"]

    def test_thresholds(self):
        self.assertTrue(all(self.decide().values()))
        self.assertFalse(self.decide(niqe=.1)["nr"])
        self.assertFalse(self.decide(niqe=0)["nr"])
        self.assertFalse(self.decide(mse=1.001)["mse"])
        self.assertFalse(self.decide(ssim=-.00051)["ssim"])
        self.assertFalse(self.decide(psnr=(1.,-.1,0.))["psnr_or_efficiency"])
        with self.assertRaises(ValueError):
            self.decide(psnr=(1.,1.))

    def test_speed_exemption(self):
        for variant, drop, speed, ok in [("e",-.05,1.1,True), ("e",-.05,1.099,False),
                                         ("e",-.051,1.5,False), ("p",-.01,1.5,False)]:
            self.assertEqual(self.decide(variant, (drop,)*3, speed=speed)["psnr_or_efficiency"], ok)

    def test_pairing(self):
        row = dict(psnr=20., ssim=.90, mse=200.)
        a = dict(mean=row, images=[dict(row, file="a")])
        self.assertEqual(differences(a, a, FR)["psnr"], 0)
        for bad in [dict(a, images=[dict(row, file="b")]), dict(a, images=a["images"]*2),
                    dict(a, mean=dict(row, psnr=22.))]:
            with self.assertRaises(ValueError):
                differences(a, bad, FR)

    def test_throughput(self):
        rows = [dict(ms=10, position=i%4, peak_increment_mib=1) for i in range(8)]
        rows[0]["ms"] = 90
        block = dict(records=dict(net=rows))
        self.assertEqual(timing(block, "net"), dict(ms=10, fps=50, mib=1))
        rows.pop()
        with self.assertRaises(ValueError):
            timing(block, "net")


if __name__ == "__main__":
    unittest.main()
