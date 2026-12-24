# Tool calls: phi-4-mini-q4km

model phi-4-mini-q4km, temperature 1.0, runs 3, note first version of the server's tool support

| prompts | right tool | right tool and arguments |
|---|---:|---:|
| one call | 53/54 | 46/54 |
| several calls | 14/15 | 14/15 |
| no call | 21/21 | 21/21 |
| **all** | 88/90 | 81/90 |

## Wrong (9)

- event (seed 1): create_event({"title": "Dentist appointment", "date": "2027-01-14", "start_time": "15:30", "duration_minutes": 60, "attendees": []}); tool_calls
- currency-decimal (seed 1): no call; said 'To convert the currency from euros to British pounds, I will use the "convert_currency" tool. Here is the function call:\n\n```python\nconvert_currency(amount=89.5'; stop
- contact-nested (seed 1): add_contact({"name": "Maria Lopez", "address": {"street": "12 Elm Street", "city": "Austin", "zip": "78701"}, "phone": ""}); tool_calls
- two-cities (seed 1): no call; said "I'm sorry, but I currently don't have the capability to directly compare weather data between two cities. I can provide the current weather for either Oslo or M"; stop
- event (seed 2): create_event({"title": "Dentist Appointment", "date": "2027-01-14", "start_time": "15:30", "duration_minutes": 60, "attendees": []}); tool_calls
- contact-nested (seed 2): add_contact({"name": "Maria Lopez", "address": {"street": "12 Elm Street", "city": "Austin", "zip": "78701"}, "phone": ""}); tool_calls
- event (seed 3): create_event({"title": "Dentist Appointment", "date": "2027-01-14", "start_time": "15:30", "duration_minutes": 60}); tool_calls
- timer (seed 3): set_timer({"seconds": 720, "label": "12 minutes"}); tool_calls
- contact-nested (seed 3): add_contact({"name": "Maria Lopez", "address": {"street": "12 Elm Street", "city": "Austin", "zip": "78701"}, "phone": "N/A"}); tool_calls
