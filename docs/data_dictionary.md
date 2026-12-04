# Data dictionary

The internship workbook contains 52 weeks of activity. Dataset currency units and duration units are unspecified.

| Sheet | Column | Workbook type | Meaning and use |
|---|---|---|---|
| Users | UserID | Text | Unique user key, validated against Transactions |
| Users | UserName | Text | User name, kept in original workbook |
| Users | Age | Integer | User age, unused |
| Users | Gender | Text | Recorded user gender, unused |
| Users | Email | Text | User email, kept in original workbook |
| Teachers | TeacherID | Text | Unique teacher key used for historical attribution |
| Teachers | TeacherName | Text | Instructor name, kept in original workbook |
| Teachers | Age | Integer | Instructor age, unused |
| Teachers | Gender | Text | Recorded instructor gender, unused |
| Teachers | Expertise | Text | Recorded expertise label, descriptive |
| Teachers | YearsOfExperience | Integer | Experience in years, descriptive snapshot |
| Teachers | TeacherRating | Numeric | Recorded rating, descriptive snapshot |
| Courses | CourseID | Text | Unique course key, used for grouping and joins |
| Courses | CourseName | Text | Display label, 58 distinct labels across 60 courses |
| Courses | CourseCategory | Text | 12 catalog labels, used in forecasting under stability assumption |
| Courses | CourseType | Text | Free or Paid, used under stability assumption |
| Courses | CourseLevel | Text | Three levels, used under stability assumption |
| Courses | CoursePrice | Numeric | Listed price in unspecified currency units, used in EDA and scenario |
| Courses | CourseDuration | Numeric | Recorded duration, descriptive snapshot |
| Courses | CourseRating | Numeric | Recorded rating, descriptive snapshot |
| Transactions | TransactionID | Text | Unique activity row key |
| Transactions | UserID | Text | Validated user foreign key, excluded from outputs |
| Transactions | CourseID | Text | Many-to-one foreign key to Courses |
| Transactions | TransactionDate | Date | Event date, Wednesday-aligned weeks |
| Transactions | Amount | Numeric | Recorded amount, additive in unspecified currency units |
| Transactions | PaymentMethod | Text | Recorded method category, excluded from analytics exports |
| Transactions | TeacherID | Text | Many-to-one foreign key to Teachers |

Derivations include Week (Wednesday start), Demand (transaction rows), Revenue (amount sum), Origin (most recent completed Wednesday-start week) and Horizon (one or two weeks from the origin). The workbook lacks enrollment IDs, launch dates, currency, refund fields and payment status. Course IDs connect to several instructors through transaction records.
