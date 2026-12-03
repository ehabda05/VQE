import csv, os, sys
from datetime import datetime

# Folder where every experiment saves its results, at the top of the repository
OUTPUTS_FOLDER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs")

# Copies everything written to the console into a text file as well
class ConsoleLog:
    def __init__(self, console, log_file):
        self.console = console
        self.log_file = log_file
    def write(self, text):
        self.console.write(text)
        self.log_file.write(text)
    def flush(self):
        self.console.flush()
        self.log_file.flush()

# Creates the outputs folder and returns the file path for this run, without an extension
def build_output_path(script_name, run_name):
    os.makedirs(OUTPUTS_FOLDER, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return os.path.join(OUTPUTS_FOLDER, f"{script_name}_{run_name}_{timestamp}")

# Saves everything printed from now on into <output_path>.txt, starting with the run's arguments
def save_console_output(output_path):
    log_file = open(f"{output_path}.txt", "w")
    sys.stdout = ConsoleLog(sys.stdout, log_file)
    print(f"Script: {os.path.basename(sys.argv[0])}")
    print(f"Arguments: {' '.join(sys.argv[1:])}")
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

# Writes result rows (dicts with the same keys) to <output_path><suffix>.csv
def save_results_csv(output_path, rows, suffix=""):
    with open(f"{output_path}{suffix}.csv", "w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)