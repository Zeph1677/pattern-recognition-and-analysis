"""
COMP3710 Lab Demonstration 1
Master Runner Script - Execute all parts of the lab
"""

import os
import sys
import subprocess

def print_header(title):
    """Print a formatted header"""
    print("\n" + "=" * 70)
    print(f"  {title}")
    print("=" * 70 + "\n")

def run_script(script_path, part_name):
    """Run a Python script and handle errors"""
    print_header(f"Running {part_name}")
    
    if not os.path.exists(script_path):
        print(f"ERROR: {script_path} not found!")
        return False
    
    try:
        print(f"Executing: {script_path}")
        print("-" * 70)
        result = subprocess.run(
            [sys.executable, script_path],
            cwd=os.path.dirname(script_path),
            check=False
        )
        
        if result.returncode == 0:
            print(f"\n✓ {part_name} completed successfully!")
            return True
        else:
            print(f"\n✗ {part_name} failed with return code {result.returncode}")
            return False
    
    except Exception as e:
        print(f"\n✗ Error running {part_name}: {e}")
        return False

def main():
    """Main runner function"""
    
    print_header("COMP3710 Lab Demonstration 1 - Master Run Script")
    
    print("This script will execute all three parts of the lab demonstration:")
    print("  1. Gaussian Function and Gabor Filter (Part 1)")
    print("  2. Mandelbrot and Julia Sets (Part 2)")
    print("  3. Custom Fractal - Burning Ship (Part 3)")
    print("\nNote: This lab requires PyTorch. Please ensure it is installed.")
    print("      Run: pip install torch numpy matplotlib")
    
    # Get the base directory
    base_dir = os.path.dirname(os.path.abspath(__file__))
    
    # Define scripts
    scripts = [
        ("Part1_Gaussian_and_Gabor.py", "Part 1: Gaussian Function & Gabor Filter"),
        ("Part2_Mandelbrot_Julia.py", "Part 2: Mandelbrot & Julia Sets"),
        ("Part3_Custom_Fractal.py", "Part 3: Custom Fractal - Burning Ship"),
    ]
    
    # Run scripts
    results = []
    for script_name, part_name in scripts:
        script_path = os.path.join(base_dir, script_name)
        success = run_script(script_path, part_name)
        results.append((part_name, success))
        
        # Ask user if they want to continue
        if success:
            proceed = input("\nContinue to next part? (y/n): ").lower()
            if proceed != 'y':
                print("\nLab execution paused.")
                break
    
    # Summary
    print_header("Lab Execution Summary")
    
    for part_name, success in results:
        status = "✓ COMPLETED" if success else "✗ FAILED"
        print(f"{status}: {part_name}")
    
    print("\n" + "=" * 70)
    print("Lab demonstration execution completed!")
    print("\nGenerated output files:")
    print("  - gaussian.png, sine_function.png, gabor_filter.png")
    print("  - mandelbrot_standard.png, mandelbrot_zoomed.png")
    print("  - julia_set.png, julia_set_alt.png")
    print("  - burning_ship.png, burning_ship_zoom.png")
    print("  - burning_ship_vs_mandelbrot.png, burning_ship_regions.png")
    print("=" * 70 + "\n")

if __name__ == "__main__":
    main()
