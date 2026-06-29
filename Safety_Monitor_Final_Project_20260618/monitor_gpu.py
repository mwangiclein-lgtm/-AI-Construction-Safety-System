import torch
import time
import os

def monitor_vram(interval=1):
    """Standalone utility to monitor GPU VRAM in real-time."""
    if not torch.cuda.is_available():
        print("CUDA is not available. Cannot monitor VRAM.")
        return

    device_name = torch.cuda.get_device_name(0)
    print(f"Monitoring GPU: {device_name}")
    print(f"{'Time':<10} | {'Allocated (MB)':<15} | {'Reserved (MB)':<15} | {'Free (GB)':<10}")
    print("-" * 60)

    try:
        while True:
            # Memory currently used by tensors
            allocated = torch.cuda.memory_allocated(0) / (1024**2)
            # Memory managed by the caching allocator
            reserved = torch.cuda.memory_reserved(0) / (1024**2)
            # Total hardware free memory
            free, total = torch.cuda.mem_get_info(0)
            free_gb = free / (1024**3)

            print(f"{time.strftime('%H:%M:%S'):<10} | {allocated:<15.2f} | {reserved:<15.2f} | {free_gb:<10.2f}")
            time.sleep(interval)
    except KeyboardInterrupt:
        print("\nMonitoring stopped.")

if __name__ == "__main__":
    monitor_vram()