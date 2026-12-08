#ifndef MAX30102_H
#define MAX30102_H

#include <stdbool.h>
#include <stdint.h>
#include "driver/i2c_master.h"
#include "esp_err.h"

#define MAX30102_I2C_ADDR          0x57
#define MAX30102_PART_ID           0x15

// Registers
#define MAX30102_REG_INTR_STATUS_1 0x00
#define MAX30102_REG_INTR_STATUS_2 0x01
#define MAX30102_REG_FIFO_WR_PTR   0x04
#define MAX30102_REG_OVF_COUNTER   0x05
#define MAX30102_REG_FIFO_RD_PTR   0x06
#define MAX30102_REG_FIFO_DATA     0x07
#define MAX30102_REG_FIFO_CONFIG   0x08
#define MAX30102_REG_MODE_CONFIG   0x09
#define MAX30102_REG_SPO2_CONFIG   0x0A
#define MAX30102_REG_LED1_PA       0x0C
#define MAX30102_REG_LED2_PA       0x0D
#define MAX30102_REG_PART_ID       0xFF

esp_err_t max30102_init(i2c_master_bus_handle_t bus_handle);
esp_err_t max30102_wakeup(void);
esp_err_t max30102_sleep(void);
bool      max30102_read_ir(uint32_t *ir_value);

#endif // MAX30102_H