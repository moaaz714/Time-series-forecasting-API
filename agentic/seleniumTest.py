from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.common.by import By
from selenium.webdriver.common.keys import Keys
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
import time
service= Service(executable_path="chromedriver.exe")
driver= webdriver.Chrome(service=service)

driver.get("https://demo.elisapolystar.com/Kalix/#/")

WebDriverWait(driver, 100).until(                                                                       #wait untill this element is located
    EC.presence_of_element_located((By.CSS_SELECTOR, ".ng-pristine.ng-invalid.ng-touched"))             #crash the program if it is not found
)                                                                                                       #in 5 seconds
                                                                                                         
                                                                                                         
inputs = driver.find_elements(By.CLASS_NAME, "ng-invalid")


inputs[1].send_keys("polytam_ca" )

inputs[2].send_keys("Xsense123" )

inputs[2].send_keys(Keys.ENTER )


wait = WebDriverWait(driver, 50)


ok_button = wait.until(EC.element_to_be_clickable((By.XPATH, "//button[normalize-space()='OK']")))
                       
ok_button.click()
                       


#driver.quit()
while True:
    pass