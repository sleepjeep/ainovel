import traceback
import sys

print("Starting program...")
try:
    with open('main.py', 'r') as f:
        code = f.read()
    exec(code)
except Exception as e:
    print(f"Error occurred: {type(e).__name__}: {e}")
    print("Traceback:")
    traceback.print_exc()
    sys.exit(1)
