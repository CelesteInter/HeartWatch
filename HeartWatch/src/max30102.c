#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "driver/i2c_master.h"
#include "esp_log.h"
#include "max30102.h"

static const char *TAG = "max30102";
static i2c_master_dev_handle_t max30102_dev = NULL;

static esp_err_t max30102_write(uint8_t reg, uint8_t value) {
    if (max30102_dev == NULL) {
        return ESP_ERR_INVALID_STATE;
    }
    uint8_t data[] = {reg, value};
    return i2c_master_transmit(max30102_dev, data, sizeof(data), 50);
}

static esp_err_t max30102_read(uint8_t reg, uint8_t *data, size_t length) {
    if (max30102_dev == NULL) {
        return ESP_ERR_INVALID_STATE;
    }
    return i2c_master_transmit_receive(max30102_dev, &reg, 1, data, length, 50);
}

esp_err_t max30102_init(i2c_master_bus_handle_t bus_handle) {
    if (max30102_dev == NULL) {
        i2c_device_config_t dev_cfg = {
            .dev_addr_length = I2C_ADDR_BIT_LEN_7,
            .device_address  = MAX30102_I2C_ADDR,
            .scl_speed_hz    = 100000,
        };
        esp_err_t add_err = i2c_master_bus_add_device(bus_handle, &dev_cfg, &max30102_dev);
        if (add_err != ESP_OK) {
            return add_err;
        }
    }

    uint8_t part_id = 0;
    esp_err_t result = max30102_read(MAX30102_REG_PART_ID, &part_id, 1);
    if (result != ESP_OK) {
        return result;
    }
    if (part_id != MAX30102_PART_ID) {
        ESP_LOGE(TAG, "Unexpected MAX30102 part ID: 0x%02X (expected 0x15)", part_id);
        return ESP_ERR_INVALID_RESPONSE;
    }

    // Soft reset
    esp_err_t err = max30102_write(MAX30102_REG_MODE_CONFIG, 0x40);
    if (err != ESP_OK) return err;
    vTaskDelay(pdMS_TO_TICKS(10));

    // Clear interrupt status and FIFO pointers
    uint8_t dummy;
    max30102_read(MAX30102_REG_INTR_STATUS_1, &dummy, 1);
    max30102_read(MAX30102_REG_INTR_STATUS_2, &dummy, 1);
    if ((err = max30102_write(MAX30102_REG_FIFO_WR_PTR, 0x00)) != ESP_OK) return err;
    if ((err = max30102_write(MAX30102_REG_OVF_COUNTER, 0x00)) != ESP_OK) return err;
    if ((err = max30102_write(MAX30102_REG_FIFO_RD_PTR, 0x00)) != ESP_OK) return err;

    // FIFO_ROLLOVER_EN = 1 (bit 4), SMP_AVE = 000 (no averaging)
    if ((err = max30102_write(MAX30102_REG_FIFO_CONFIG, 0x10)) != ESP_OK) return err;

    // ADC_RGE = 11 (16384 nA), SPO2_SR = 001 (100 sps), LED_PW = 11 (411 us, 18-bit)
    if ((err = max30102_write(MAX30102_REG_SPO2_CONFIG, 0x67)) != ESP_OK) return err;

    // LED1 (Red) = ~3.0 mA (visual indicator), LED2 (IR) = ~12.6 mA (primary pulse signal)
    if ((err = max30102_write(MAX30102_REG_LED1_PA, 0x0F)) != ESP_OK) return err;
    if ((err = max30102_write(MAX30102_REG_LED2_PA, 0x3F)) != ESP_OK) return err;

    // SpO2 mode (0x03): samples Red (bytes 0..2) + IR (bytes 3..5)
    if ((err = max30102_write(MAX30102_REG_MODE_CONFIG, 0x03)) != ESP_OK) return err;

    return ESP_OK;
}

esp_err_t max30102_wakeup(void) {
    max30102_write(MAX30102_REG_FIFO_WR_PTR, 0x00);
    max30102_write(MAX30102_REG_OVF_COUNTER, 0x00);
    max30102_write(MAX30102_REG_FIFO_RD_PTR, 0x00);
    return max30102_write(MAX30102_REG_MODE_CONFIG, 0x03); // Clear SHDN bit
}

esp_err_t max30102_sleep(void) {
    return max30102_write(MAX30102_REG_MODE_CONFIG, 0x83); // Set SHDN bit (0x80)
}

bool max30102_read_ir(uint32_t *ir_value) {
    uint8_t write_pointer = 0;
    uint8_t read_pointer  = 0;
    uint8_t fifo_data[6]  = {0};

    if (max30102_read(MAX30102_REG_FIFO_WR_PTR, &write_pointer, 1) != ESP_OK ||
        max30102_read(MAX30102_REG_FIFO_RD_PTR, &read_pointer, 1) != ESP_OK ||
        write_pointer == read_pointer) {
        return false;
    }

    if (max30102_read(MAX30102_REG_FIFO_DATA, fifo_data, sizeof(fifo_data)) != ESP_OK) {
        return false;
    }

    // Bytes 0..2 = Red (18-bit), Bytes 3..5 = IR (18-bit)
    *ir_value = ((uint32_t)(fifo_data[3] & 0x03) << 16) |
                ((uint32_t)fifo_data[4] << 8) |
                (uint32_t)fifo_data[5];
    return true;
}