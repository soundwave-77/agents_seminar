import os
import unittest
from unittest import mock

from fli.mcp import server as fli_server

from travel_agent.mcp_servers import create_fli_server


class FlightResultLimitTests(unittest.TestCase):
    def test_server_limits_large_results_without_changing_returned_options(self):
        connection = create_fli_server()
        with mock.patch.dict(os.environ, connection.params.env):
            config = fli_server.FlightSearchConfig()
        params = fli_server.FlightSearchParams(
            origin="BER",
            destination="LIS",
            departure_date="2026-12-08",
            return_date="2026-12-12",
        )
        for count in (0, 3, 177):
            with self.subTest(count=count):
                options = [
                    {
                        "price": 100 + i,
                        "currency": "EUR",
                        "legs": [{"flight_number": f"TEST{i}"}],
                        "booking_token": f"booking-{i}",
                    }
                    for i in range(count)
                ]
                with (
                    mock.patch.object(fli_server, "CONFIG", config),
                    mock.patch.object(fli_server, "SearchFlights") as search,
                    mock.patch.object(
                        fli_server,
                        "_serialize_flight_result",
                        side_effect=lambda flight, is_round_trip: flight,
                    ),
                ):
                    search.return_value.search.return_value = options
                    result = fli_server._execute_flight_search(params)

                self.assertTrue(result["success"])
                self.assertEqual(result["count"], min(count, 5))
                self.assertEqual(result["flights"], options[:5])
                self.assertEqual(len(options), count)
