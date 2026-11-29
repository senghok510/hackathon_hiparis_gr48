import sys; sys.path.insert(0, '/workspace/va/scripts')
import pretext as P
from common import *
nl = np.load(f'{ROOT}/feat/sif300_nonlex.npy').astype(np.float32)
P.TASKS['nrc_from_nonlex'] = dict(X=lambda: nl, Y=P.cols('B') + ['ctx_extreme_negative_fraction', 'ctx_extreme_positive_fraction', 'ctx_high_arousal_fraction', 'ctx_lexical_emotional_magnitude_mean'], rows=None)
P.TASKS['excl_from_nonlex_fr'] = dict(X=lambda: nl, Y=['exclamation_present', 'exclamation_density', 'native_end_exclamation'], rows=P.fr)
for n in sys.argv[1:]: P.run(n)
