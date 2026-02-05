"""
Flight execution logic for DJI Tello drone.

New flight patterns can be added as methods or subclasses.
"""

import time
from threading import Thread, Event


class FlightExecutor:
    def __init__(self, tello, stats):
        self.tello = tello
        self.stats = stats
        self.flight_thread = None
        self.flight_complete = Event()
        self.flight_error = None
        self.interrupted = False

    def _flight_worker(self):
        """Execute flight pattern in background thread"""
        try:
            # 1. Takeoff
            print("\n1. Taking off...")
            self.tello.takeoff()
            self.stats.track_command('takeoff')
            print("   ✓ Airborne")
            time.sleep(3)

            if self.interrupted:
                return

            # 2. Descend to 30cm altitude
            print("\n2. Descending to 30cm altitude...")
            try:
                current_height = self.tello.get_height()
                print(f"   Current height: {current_height}cm")

                if current_height > 30:
                    descent = current_height - 30
                    if descent >= 20:
                        if descent > 50:
                            descent = 50
                        print(f"   Descending {descent}cm...")
                        self.tello.move_down(descent)
                        self.stats.track_command(f'down {descent}')
                        time.sleep(3)

                        final_height = self.tello.get_height()
                        print(f"   Final height: {final_height}cm")
                    else:
                        print(f"   Already close to target (descent would be {descent}cm < 20cm minimum)")
                else:
                    print(f"   Already at or below target altitude")

            except Exception as e:
                print(f"   ⚠️  Could not read height sensor: {e}")
                print(f"   Proceeding with flight at current altitude")

            if self.interrupted:
                return

            # 3. Stabilize
            print("\n3. Stabilizing at 30cm for 5 seconds...")
            for _ in range(50):
                if self.interrupted:
                    return
                time.sleep(0.1)

            # 4. 360° rotation
            print("\n4. Executing 360° rotation (8 × 45°)...")
            for i in range(8):
                if self.interrupted:
                    return
                print(f"   Step {i+1}/8: Rotating 45° clockwise...")
                self.tello.rotate_clockwise(45)
                self.stats.track_command('cw 45')
                for _ in range(30):
                    if self.interrupted:
                        return
                    time.sleep(0.1)
                print(f"   Holding position...")
                for _ in range(30):
                    if self.interrupted:
                        return
                    time.sleep(0.1)

            if self.interrupted:
                return

            # 5. Final hover
            print("\n5. Final hover (5 seconds)...")
            for _ in range(50):
                if self.interrupted:
                    return
                time.sleep(0.1)

            # 6. Land
            print("\n6. Landing...")
            self.tello.land()
            self.stats.track_command('land')
            print("   ✓ Landed safely")

        except Exception as e:
            self.flight_error = e
        finally:
            self.flight_complete.set()

    def start_flight(self):
        """Start flight in background thread"""
        self.flight_complete.clear()
        self.flight_error = None
        self.interrupted = False

        self.flight_thread = Thread(target=self._flight_worker)
        self.flight_thread.start()

    def interrupt_flight(self):
        """Signal flight to stop"""
        self.interrupted = True

    def is_complete(self):
        """Check if flight is complete"""
        return self.flight_complete.is_set()

    def wait_for_completion(self, timeout=None):
        """Wait for flight to complete"""
        return self.flight_complete.wait(timeout)

    def get_error(self):
        """Get any flight error"""
        return self.flight_error
