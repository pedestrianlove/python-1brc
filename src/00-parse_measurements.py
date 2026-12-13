#!/usr/bin/env python3
"""Parse measurements.txt using loops and compute average temperature per station."""

def parse_measurements(file_path):
    """
    Parse the measurements file and compute average temperature per station.
    
    Args:
        file_path: Path to measurements.txt file with format: station_name;temperature
    
    Returns:
        dict: Mapping of station_name -> {"avg": float, "count": int, "min": float, "max": float}
    """
    # Dictionary to accumulate sum, count, min, max per station
    station_data = {}
    
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            
            # Split on the first semicolon to handle station names with semicolons/commas
            # Format: station_name;temperature
            parts = line.split(";", 1)
            if len(parts) != 2:
                continue
            
            station_name = parts[0].strip()
            temperature_str = parts[1].strip()
            
            try:
                temperature = float(temperature_str)
            except ValueError:
                continue
            
            if station_name not in station_data:
                station_data[station_name] = {
                    "sum": temperature,
                    "count": 1,
                    "min": temperature,
                    "max": temperature,
                }
            else:
                data = station_data[station_name]
                data["sum"] += temperature
                data["count"] += 1
                if temperature < data["min"]:
                    data["min"] = temperature
                if temperature > data["max"]:
                    data["max"] = temperature
    
    # Compute averages and build result dict
    result = {}
    for station_name, data in station_data.items():
        result[station_name] = {
            "avg": data["sum"] / data["count"],
            "count": data["count"],
            "min": data["min"],
            "max": data["max"],
        }
    
    return result


def main():
    file_path = "/home/jsl/Work/python-1brc/measurements.txt"
    result = parse_measurements(file_path)
    
    # Print summary
    print(f"Processed {len(result)} stations")
    for station in sorted(result.keys())[:10]:
        stats = result[station]
        print(f"  {station}: avg={stats['avg']:.1f}°C, count={stats['count']}, min={stats['min']:.1f}°C, max={stats['max']:.1f}°C")
    
    # Print total
    print(f"  ... and {len(result) - 10} more stations")


if __name__ == "__main__":
    main()