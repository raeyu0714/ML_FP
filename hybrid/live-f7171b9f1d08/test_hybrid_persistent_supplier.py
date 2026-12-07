import random
import unittest
from hybrid_persistent_supplier import OrderedSamplerBlocks

class BlockTests(unittest.TestCase):
    def test_cached_blocks_match_original(self):
        rng=random.Random(53)
        count=[0]
        def draw():
            count[0]+=1
            return rng.sample(range(100),25)
        cached=OrderedSamplerBlocks(draw,rng.getstate,25,100)
        for start,updates in [(12,2),(14,2),(12,1),(20,4),(0,1)]:
            ref=random.Random(53)
            first,last=start*8,(start+updates)*8
            blocks={};positions=[]
            for n in range((last-1)//25+1):
                indices=ref.sample(range(100),25)
                if (n+1)*25<=first:continue
                blocks[str(n)]=indices
                positions.extend((i,indices[i-n*25]) for i in range(max(first,n*25),min(last,(n+1)*25)))
            self.assertEqual(cached.window(start,updates),(positions,blocks,ref.getstate()))
        self.assertEqual(count[0],8)

if __name__=='__main__':unittest.main()
