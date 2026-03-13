import firebase_admin
from firebase_admin import credentials, db
# Path to the service account key file
cred = credentials.Certificate("firebase_service_key.json")
firebase_admin.initialize_app(cred, {'databaseURL':
'https://ee361hw2-default-rtdb.firebaseio.com/'})
# Read data to the database
ref = db.reference('/')
data = ref.get()
# jfc this fills terminal print(f"Read from Firebase: {data}")
