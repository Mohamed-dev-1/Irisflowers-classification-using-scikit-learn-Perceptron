import numpy as np # A math library that handles arrays and matrix operations
import pandas as pd # A math library used to read data and tables like "excel"
import matplotlib.pyplot as plt # A library used to draw graphs


def load_data():
    URL_ = 'iris.data' # "URL_" is just a variable carrying the name of the data file
    data = pd.read_csv(URL_, header=None) # open the data file of "URL_" which is "iris.data" and read the content as a table , why as a table ?
    # because the content of the file "iris.data" is already structured like a table.
    print(data) # print that table read by "pd.read_csv"


    # make the dataset linearly separable :

    data = data[:100] # keep only the 100 rows, which are the data of "Setosa" and "Versicolor"
    data[4] = np.where(data.iloc[:, -1] == 'Iris-setosa', 0, 1) #Go through every flower name column one by one and ask: "Is this flower a setosa?" => [YES → write 0 || NO → write 1] on the flower name column of the data table .
    data = np.asmatrix(data, dtype='float64') # converts the pandas data table into a numpy matrix , which is the suitable table format of perceptron to work on.
    return data # return a matrix table that is clearn and ready to work on by the perceptron.


data = load_data() # call the function "load_data.py" and stores the result to the data ready
plt.scatter(np.array(data[:50, 0]), np.array(data[:50, 2]), marker='o', label='setosa')
plt.scatter(np.array(data[50:, 0]), np.array(data[50:, 2]), marker='x', label='versicolor')
plt.xlabel('petal length') # name the X axis petal length
plt.ylabel('sepal length') # name the Y axis sepal length
plt.legend() # Shows the little box in the corner explaining what dots mean and what crosses mean.
plt.show() # display the graph









'''
============ The big picture of this file's role ============ 

this file does only 1 job which is :

 - take the raw "iris.data" file and turn it into clean numbers .

 - after turning the file into numbers it makes the perceptron can work with it .

 - then draw a graph to visualize the data .





you can think of it like this :

raw data file       ->  clean numbers matrix
(text + decimals)       (pure math that the perceptron understands)




============ The Imports role ============ 

"import numpy as np"

- numpy : a math library that handles arrays and matrix operations .

- as np : this is just a nickname so instead of writing "numpy.something" everytime
  we use that nickname "np.something"

------------------------------------------------------------

"import pandas as pd"

- pandas : a library for reading and handling data tables like "Excel" but in python .

- as pd : same idea just a nickname .

------------------------------------------------------------

"import matplotlib.pyplot as plt"

- matplotlib.pyplot : we use this library to draw the graphs

- as plt : nickname . 


============ The Function "load_data()" ============ 

- def load_data(): => this is the function definition , 
    so we create a function that we may call it later named "load_data()"

- URL_ = 'iris.data' => this is just a variable storing the name of the data file.

- data = pd.read_csv(URL_, header=None) 

    => python knows which file to open by "URL_" which has the file name to open , but the file must be in the same project 
    
    => header=None : this tells "pandas" this file HAS NO COLUMN TITLES , just raw data ,
    without "header=None" -> pandas would treat the first row of data as column names and it is wrong !!
    
    
    so that line's job is : open the file and read it as a table ,
    there are other ways to read the file like : "sql" "json" "xml" ... etc

        why do we specifically read it as a table ?
        => because the data in "iris.data" file is already structured as a table (rows and columns)
    

- print(data) : just prints the result after opening the file and read it as a table ,
        
        => the result would be like this :

                0    1    2    3              4
                0   5.1  3.5  1.4  0.2    Iris-setosa
                1   4.9  3.0  1.4  0.2    Iris-setosa
                2   4.7  3.2  1.3  0.2    Iris-setosa
                ...
                149 5.9  3.0  5.1  1.8  Iris-virginica


- data = data[:100]
    => keep only the first 100 rows which are : Setosa and Versicolor data
    
    => We remove virginica because a basic perceptron can only separate 2 classes, not 3. So we keep only setosa and versicolor.


- data[4] = np.where(data.iloc[:, -1] == 'Iris-setosa', 0, 1)

    => the lines role is :
    
        Go through every flower name column one by one and ask: "Is this flower a setosa?"
            
            YES → write 0
            NO  → write 1
            
    => now let's break it deeply :
    
        - data.iloc[:,-1] -> select the last column (flower name)
            iloc -> select by position
            [:,-1] -> all rows , last column
            
        - == 'Iris-setosa' : this checks each value "is it setosa ? "
        
        - np.where(condition , 0 ,1) -> works like if/else , [looks like the ternary operator of c++ => ( condition ? expression_if_true : expression_if_false; )]
            if name == 'Iris-setosa' -> write 0
            else (it's 'versicolor') -> write 1
            
        - data[4] = ... -> replace column 4 (which has the flowers name) with 0 if condition satisfies and 1 if not.
        
        
        so after all that column 4 (which has flowers name) will be :
        
                BEFORE              AFTER
                'Iris-setosa'    →    0
                'Iris-setosa'    →    0
                'Iris-versicolor'→    1
                'Iris-versicolor'→    1
                
                
    why have we replaced text with numbers :
    => because Perceptron can only work with numbers as it's going to 
        do some math by getting inputs then products them with weights
        then some functions like "sigmoid" then outputs .
        

- data = np.asmatrix(data, dtype='float64')

    => Two things happening here:
        
        np.asmatrix(data) => converts the pandas table into a numpy matrix 
        —> a pure mathematical grid of numbers. This is the format the perceptron needs.
        
        dtype='float64' => make sure every single value is a decimal number (float). Without this, mixing text-converted-to-numbers could cause type errors.

- return data
    => Send the clean, processed matrix back to whoever called this function. 


============ outside the function (like "main") ============ 



plt.scatter(np.array(data[:50, 0]), np.array(data[:50, 2]), marker='o', label='setosa')
    => Draw the setosa dots on the graph : 

            data[:50, 0] → rows 0 to 49 (setosa), column 0 (sepal length) → this is the X axis
            data[:50, 2] → rows 0 to 49 (setosa), column 2 (petal length) → this is the Y axis
            
            np.array(...) → convert matrix slice to array for plotting
            
            marker='o' → draw as dots ●
            
            label='setosa' → name for the legend


pythonplt.scatter(np.array(data[50:, 0]), np.array(data[50:, 2]), marker='x', label='versicolor')
    
            => Same thing but for versicolor crosses.

                data[50:, 0] → rows 50 to 99 (versicolor), column 0
                
                data[50:, 2] → rows 50 to 99 (versicolor), column 2
                
                marker='x' → draw as crosses ×



Summary — What this file does in 6 steps:


1. Open iris.data file
        ↓
2. Keep only first 100 rows (setosa + versicolor)
        ↓
3. Replace text labels with numbers (setosa=0, versicolor=1)
        ↓
4. Convert everything to a pure number matrix
        ↓
5. Return that clean matrix
        ↓
6. Draw a graph showing the 2 groups visually




'''












































