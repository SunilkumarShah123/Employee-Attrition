import csv, os
from django.core.management.base import BaseCommand
from dashboard.models import Employee

class Command(BaseCommand):
    def handle(self, *args, **kwargs):
        path = os.path.join('dashboard', 'data', 'hr_data.csv')

        with open(path, newline='', encoding='utf-8') as f:
            reader = csv.DictReader(f)

            for row in reader:
                Employee.objects.create(
                    satisfaction_level=float(row['satisfaction_level']),
                    last_evaluation=float(row['last_evaluation']),
                    number_project=int(row['number_project']),
                    average_monthly_hours=int(row['average_montly_hours']),
                    time_spend_company=int(row['time_spend_company']),
                    work_accident=bool(int(row['Work_accident'])),
                    left=bool(int(row['left'])),
                    promotion_last_5years=bool(int(row['promotion_last_5years'])),
                    department=row['Department'],
                    salary=row['salary']
                )

        print("CSV DATA LOADED SUCCESSFULLY")
