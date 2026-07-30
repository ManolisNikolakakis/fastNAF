import pickle
import sys
import pprint


def print_pickle(filepath):
    try:
        with open(filepath, "rb") as f:
            data = pickle.load(f)
    except FileNotFoundError:
        print(f"Error: File '{filepath}' not found.")
        sys.exit(1)
    except pickle.UnpicklingError:
        print(f"Error: Could not unpickle '{filepath}'. The file may be corrupted or not a valid pickle file.")
        sys.exit(1)

    if isinstance(data, dict):
        print(f"Pickle contains a dict with {len(data)} key(s):\n")
        for key, value in data.items():
            print(f"Key: {key!r}")
            print(f"Value: ", end="")
            pprint.pprint(value)
            print()
    else:
        print(f"Note: Pickle data is not a dict (type: {type(data).__name__}).")
        print("Contents:")
        pprint.pprint(data)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python read_pickle.py <path_to_pickle_file>")
        sys.exit(1)

    print_pickle(sys.argv[1])
