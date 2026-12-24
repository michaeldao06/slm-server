# Tool calls: phi-4-mini-q4km

model phi-4-mini-q4km, temperature 0.0, runs 1, note after the control-token fix, sequential scheduler

| prompts | right tool | right tool and arguments |
|---|---:|---:|
| one call | 18/18 | 16/18 |
| several calls | 5/5 | 5/5 |
| no call | 7/7 | 7/7 |
| **all** | 30/30 | 28/30 |

## Wrong (2)

- event (seed 1): create_event({"title": "Dentist Appointment", "date": "2027-01-14", "start_time": "15:30", "duration_minutes": 60, "attendees": ["your_email@example.com"]}); tool_calls
- contact-nested (seed 1): add_contact({"name": "Maria Lopez", "address": {"street": "12 Elm Street", "city": "Austin", "zip": "78701"}, "phone": ""}); tool_calls
