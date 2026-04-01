from django.db import models

class Employee(models.Model):
    satisfaction_level = models.FloatField()
    last_evaluation = models.FloatField()
    number_project = models.IntegerField()
    average_monthly_hours = models.IntegerField()
    time_spend_company = models.IntegerField()
    work_accident = models.BooleanField()
    left = models.BooleanField()  
    promotion_last_5years = models.BooleanField()
    department = models.CharField(max_length=100)
    salary = models.CharField(max_length=50)

    def __str__(self):
        return f"{self.department} - {self.salary}"
