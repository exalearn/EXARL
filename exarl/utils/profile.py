# This material was prepared as an account of work sponsored by an agency of the
# United States Government.  Neither the United States Government nor the United
# States Department of Energy, nor Battelle, nor any of their employees, nor any
# jurisdiction or organization that has cooperated in the development of these
# materials, makes any warranty, express or implied, or assumes any legal
# liability or responsibility for the accuracy, completeness, or usefulness or
# any information, apparatus, product, software, or process disclosed, or
# represents that its use would not infringe privately owned rights. Reference
# herein to any specific commercial product, process, or service by trade name,
# trademark, manufacturer, or otherwise does not necessarily constitute or imply
# its endorsement, recommendation, or favoring by the United States Government
# or any agency thereof, or Battelle Memorial Institute. The views and opinions
# of authors expressed herein do not necessarily state or reflect those of the
# United States Government or any agency thereof.
#                 PACIFIC NORTHWEST NATIONAL LABORATORY
#                            operated by
#                             BATTELLE
#                             for the
#                   UNITED STATES DEPARTMENT OF ENERGY
#                    under Contract DE-AC05-76RL01830
import exarl.utils.candleDriver as cd
from pathlib import Path
import functools
import time


def PROFILE(func):
    """Profile calls using the current CANDLE settings, once MPI is initialized."""
    @functools.wraps(func)
    def wrapper_profile(*args, **kwargs):
        mode = cd.lookup_params('profile')
        if mode not in ('line', 'mem'):
            return func(*args, **kwargs)

        from mpi4py import MPI
        comm = MPI.COMM_WORLD
        suffix = f'_rank{comm.rank}' if comm.size > 1 else ''
        directory = Path(cd.lookup_params('output_dir', '.')) / 'Profile'
        directory.mkdir(parents=True, exist_ok=True)
        # Multiple decorated functions can contribute to the same rank's report.
        with (directory / f'{mode}_profile{suffix}.txt').open('a') as stream:
            if mode == 'line':
                from line_profiler import LineProfiler
                profiler = LineProfiler()
                try:
                    return profiler(func)(*args, **kwargs)
                finally:
                    profiler.print_stats(stream=stream)

            from memory_profiler import profile
            return profile(func, stream=stream)(*args, **kwargs)

    return wrapper_profile

# Based on https://realpython.com/primer-on-python-decorators/


def DEBUG(func):
    """Print the function signature and return value

    Parameters
    ----------
    func : function
        function to be wrapped for debugggin

    Returns
    -------
    function
        debug wrapper
    """
    @functools.wraps(func)
    def wrapper_debug(*args, **kwargs):
        args_repr = [repr(a) for a in args]
        kwargs_repr = [f"{k}={v!r}" for k, v in kwargs.items()]
        signature = ", ".join(args_repr + kwargs_repr)
        print(f"Calling {func.__name__}({signature})")
        value = func(*args, **kwargs)
        print(f"{func.__name__!r} returned {value!r}")
        return value
    return wrapper_debug

# Based on https://realpython.com/primer-on-python-decorators/


def TIMER(func):
    """Print the runtime of the decorated function

    Parameters
    ----------
    func : function
        function to be wrapped for printing runtime

    Returns
    -------
    function
       timer wrapper function that returns the function return value
    """
    @functools.wraps(func)
    def wrapper_timer(*args, **kwargs):
        start_time = time.perf_counter()
        value = func(*args, **kwargs)
        end_time = time.perf_counter()
        run_time = end_time - start_time
        print(f"Finished {func.__name__!r} in {run_time:.4f} secs")
        return value
    return wrapper_timer

def TIMERET(func):
    """Print the runtime of the decorated function

    Parameters
    ----------
    func : function
        function to be wrapped for printing runtime

    Returns
    -------
    function
       timer wrapper function that returns the runtime of the function
    """
    @functools.wraps(func)
    def wrapper_timer(*args, **kwargs):
        start_time = time.perf_counter()
        value = func(*args, **kwargs)
        end_time = time.perf_counter()
        run_time = end_time - start_time
        print(f"Finished {func.__name__!r} in {run_time:.4f} secs")
        return run_time
    return wrapper_timer
