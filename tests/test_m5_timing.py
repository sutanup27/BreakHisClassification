import unittest
from tools.verify_m5_timing import check_profile


class M5TimingTests(unittest.TestCase):
    def test_raw_summary_mismatch_is_rejected(self):
        profile=dict(samples_ms=[1.,2.,3.,4.],median_ms=2.5,p95_ms=4.,warmup=2,batch_size=1,input_shape=[1,3,224,224])
        protocol=dict(repeats=4,warmup=2)
        check_profile(profile,protocol)
        profile['median_ms']=1
        with self.assertRaises(ValueError):check_profile(profile,protocol)


if __name__=='__main__':unittest.main()
