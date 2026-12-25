"""Run a command and append its peak RSS and wall time: rss.py CMD [ARGS...]"""
import resource, subprocess, sys, time

t = time.time()
rc = subprocess.run(sys.argv[1:]).returncode
ru = resource.getrusage(resource.RUSAGE_CHILDREN)
print(f"peak_rss_mib={ru.ru_maxrss / 1024:.0f} wall_s={time.time() - t:.1f} rc={rc}", file=sys.stderr)
sys.exit(rc)
