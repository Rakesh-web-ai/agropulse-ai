web: python manage.py migrate --noinput && gunicorn crop_project.wsgi:application --bind 0.0.0.0:$PORT --workers 1 --threads 4 --timeout 120
