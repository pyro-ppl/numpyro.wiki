JAX is cool but docs/examples of its features are still lacking. Let's share tips while using jax here. :)

### pytree

`pytree` is a dict/tuple/array or a combination of them. Many transformations of jax works with pytree arguments. For example, we can apply `grad(f)(x)` will return a dict of grad arrays if `x` is a dict of arrays. There are also many utilities available at [jax.tree_util](https://github.com/google/jax/blob/master/jax/tree_util.py) such as

+ `tree_map`: as in the below example of `lax.scan`,
+ `tree_multimap`: as in the implementation of [velocity_verlet](https://github.com/neerajprad/numpyro/blob/master/numpyro/util.py).

### lax.scan

We can do the following
```
import jax.lax as lax
import jax.numpy as np
from jax.tree_util import tree_map

def f(trace, i):
    # create a new_trace given current trace
    next_trace = tree_map(lambda a: a + 1, trace)
    return next_trace

initial_trace = {"a": np.array([1., 2.])}
num_samples = 10
traces = lax.scan(f, initial_trace, np.arange(num_samples))
print(traces)
```
which returns
```sh
{'a': array([[ 2.,  3.],
        [ 3.,  4.],
        [ 4.,  5.],
        [ 5.,  6.],
        [ 6.,  7.],
        [ 7.,  8.],
        [ 8.,  9.],
        [ 9., 10.],
        [10., 11.],
        [11., 12.]], dtype=float32)}
```

Hope that we can jit the whole hmc loops using the above pattern.