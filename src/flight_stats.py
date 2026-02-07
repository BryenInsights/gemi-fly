"""
Flight statistics tracking for DJI Tello drone.
"""

from collections import defaultdict


class FlightStats:
    """Tracks flight telemetry, commands, and recording metadata."""

    def __init__(self) -> None:
        """Initialize all counters and telemetry fields to defaults."""
        self.start_battery: int = 0
        self.end_battery: int = 0
        self.start_temp_low: int = 0
        self.start_temp_high: int = 0
        self.end_temp_low: int = 0
        self.end_temp_high: int = 0
        self.start_time: float = 0
        self.end_time: float = 0
        self.command_count: defaultdict[str, int] = defaultdict(int)
        self.recording_filename: str | None = None
        self.frames_recorded: int = 0

    def track_command(self, command: str) -> None:
        """Increment the count for the base command word."""
        base_command = command.split()[0]
        self.command_count[base_command] += 1

    def get_flight_time(self) -> float:
        """Return total flight time in seconds, or 0 if not yet recorded."""
        if self.end_time > 0 and self.start_time > 0:
            return self.end_time - self.start_time
        return 0

    def print_report(self) -> None:
        """Print comprehensive flight report to stdout."""
        print("\n" + "="*60)
        print("FLIGHT REPORT")
        print("="*60)

        # Battery
        battery_used = self.start_battery - self.end_battery
        flight_time = self.get_flight_time()
        print(f"\n🔋 BATTERY:")
        print(f"  Start:      {self.start_battery}%")
        print(f"  End:        {self.end_battery}%")
        if flight_time > 0:
            print(f"  Used:       {battery_used}% ({battery_used/flight_time*60:.2f}%/min)")
        else:
            print(f"  Used:       {battery_used}%")

        # Temperature
        start_temp_avg = (self.start_temp_low + self.start_temp_high) / 2
        end_temp_avg = (self.end_temp_low + self.end_temp_high) / 2
        temp_change = end_temp_avg - start_temp_avg
        temp_symbol = "🔥" if temp_change > 0 else "❄️"

        print(f"\n🌡️  TEMPERATURE:")
        print(f"  Start:      {start_temp_avg:.1f}°C (Low: {self.start_temp_low}°C, High: {self.start_temp_high}°C)")
        print(f"  End:        {end_temp_avg:.1f}°C (Low: {self.end_temp_low}°C, High: {self.end_temp_high}°C)")
        print(f"  Change:     {temp_symbol} {temp_change:+.1f}°C")

        # Flight time
        minutes = int(flight_time // 60)
        seconds = int(flight_time % 60)

        print(f"\n⏱️  FLIGHT TIME:")
        if minutes > 0:
            print(f"  Total:      {minutes}m {seconds}s ({flight_time:.1f}s)")
        else:
            print(f"  Total:      {seconds}s")

        # Command count
        print(f"\n📡 COMMAND SUMMARY:")
        total_commands = sum(self.command_count.values())
        print(f"  Total:      {total_commands} commands")

        if self.command_count:
            print(f"\n  Command Breakdown:")
            sorted_commands = sorted(self.command_count.items(), key=lambda x: x[1], reverse=True)
            for cmd, count in sorted_commands:
                percentage = (count / total_commands) * 100
                print(f"    {cmd:15s} {count:3d} ({percentage:5.1f}%)")

        # Video recording info
        print(f"\n🎬 VIDEO RECORDING:")
        if self.recording_filename:
            print(f"  File:       {self.recording_filename}")
            print(f"  Frames:     {self.frames_recorded}")
            if flight_time > 0:
                print(f"  Avg FPS:    {self.frames_recorded/flight_time:.1f}")
        else:
            print(f"  Status:     No recording")

        print("\n" + "="*60)
