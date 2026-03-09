from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.chrome.options import Options
from selenium.common.exceptions import TimeoutException, NoSuchElementException
import time

class SeleniumController:
    def __init__(self, driver_path="chromedriver.exe", headless=False):
        chrome_options = Options()
        if headless:
            chrome_options.add_argument("--headless=new")
            chrome_options.add_argument("--disable-gpu")
            chrome_options.add_argument("--no-sandbox")

        service = Service(executable_path=driver_path)
        self.driver = webdriver.Chrome(service=service, options=chrome_options)
        self.wait = WebDriverWait(self.driver, 10)  # 10 seconds default timeout

    def go_to_url(self, url):
        try:
            self.driver.get(url)
            return f"✅ Navigated to {url}"
        except Exception as e:
            return f"❌ Navigation failed: {e}"

    def click_element(self, by, identifier):
        try:
            element = self.wait.until(
                EC.element_to_be_clickable((getattr(By, by.upper()), identifier))
            )
            element.click()
            return f"✅ Clicked element with {by} = {identifier}"
        except (TimeoutException, NoSuchElementException) as e:
            return f"❌ Click failed: {e}"

    def type_into_element(self, by, identifier, text):
        try:
            element = self.wait.until(
                EC.presence_of_element_located((getattr(By, by.upper()), identifier))
            )
            element.clear()
            element.send_keys(text)
            return f"✅ Typed '{text}' into element with {by} = {identifier}"
        except (TimeoutException, NoSuchElementException) as e:
            return f"❌ Typing failed: {e}"

    def quit(self):
        self.driver.quit()
        return "✅ Browser session ended"

    def inspect_page(self):
        def extract(el):
            return {
                "tag": el.tag_name,
                "type": el.get_attribute("type"),
                "name": el.get_attribute("name"),
                "id": el.get_attribute("id"),
                "placeholder": el.get_attribute("placeholder"),
                "value": el.get_attribute("value"),
                "text": el.text
            }

        inputs = self.driver.find_elements(By.TAG_NAME, "input")
        buttons = self.driver.find_elements(By.TAG_NAME, "button")
        links = self.driver.find_elements(By.TAG_NAME, "a")

        return {
            "inputs": [extract(el) for el in inputs],
            "buttons": [extract(el) for el in buttons],
            "links": [
                extract(el) for el in links
                if el.get_attribute("href") and "button" in (el.get_attribute("class") or "").lower()
            ]
        }