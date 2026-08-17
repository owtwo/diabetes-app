import streamlit as st
import numpy as np
import pickle as pk

#Loading the saved model
loaded_model = pk.load(open('trained_model.sav', 'rb'))

#creating a function for prediction

def diabetes_prediction(input_data):
    
    # changing the input_data to numpy array
    input_data_as_numpy_array = np.asarray(input_data)

    # reshape the array as we are predicting for one instance
    input_data_reshaped = input_data_as_numpy_array.reshape(1,-1)

    prediction = loaded_model.predict(input_data_reshaped)
    print(prediction)

    if (prediction[0] == 0):
        return 'The person is not diabetic'
    else:
        return 'The person is diabetic'

def main():
    st.title("Diabetes Prediction Web App")

    # getting the input data (Using number_input prevents string errors)
    Pregnancies = st.number_input("Number of pregnancies", min_value=0, step =1)
    Glucose = st.number_input("Glucose level", min_value=0)
    BloodPressure = st.number_input('Blood pressure value', min_value=0)
    SkinThickness = st.number_input('Skin thickness value', min_value=0)
    Insulin = st.number_input('Insulin level', min_value=0)
    BMI = st.number_input('BMI value', min_value=0.0, format="%.1f")
    DiabetesPedigreeFunction = st.number_input('Diabetes pedigree function value', min_value=0.0, format="%.3f")
    Age = st.number_input('Age of the person', min_value=0, step=1)


    #code for prediction
    diagnosis = ''
    
    # creating a button for prediction
    if st.button('Diabetes Test Result'):
        diagnosis = diabetes_prediction([Pregnancies,Glucose,BloodPressure,SkinThickness,Insulin,BMI,DiabetesPedigreeFunction,Age])
        st.success(diagnosis)
    
    # --- NEW RESET SECTION AT THE END ---
    st.markdown("---")  # Adds a visual dividing line

    # Checkbox to ask the user if they want to clear the entries
    confirm_clear = st.checkbox("Do you want to clear the entries and reset to zero?")
        
    if confirm_clear:
        if st.button('Confirm Reset to Zero'):
            # This completely clears the app memory and resets all number_inputs to their min_value (0 or 0.0)
            st.cache_data.clear()
            st.rerun()

if __name__ == '__main__':
    main()



